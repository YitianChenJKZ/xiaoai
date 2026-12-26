"""Admin API and page: how the owner manages the service from anywhere.

The service runs on a cloud host, so its owner uploads documents, edits memory,
reads the conversation log and tries the assistant over HTTP. The page at ``/``
holds no data. Everything under ``/api/`` needs the bearer token from
``settings.admin_token``; while no token is configured the API refuses every
request rather than run unprotected on a public address.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import hashlib
import hmac
import json
import logging
import re
from typing import Any, Callable

from aiohttp import web
from aiohttp.abc import AbstractAccessLogger
from aiohttp.typedefs import Handler, Middleware

from xiaobrain.admin_page import PAGE
from xiaobrain.brain import Brain
from xiaobrain.config import Settings
from xiaobrain.documents import NOT_TEXT, NotADocument, TooMuchText, document_text
from xiaobrain.llm.base import LLMError
from xiaobrain.speaker.base import Speaker
from xiaobrain.store import Document, DocumentTooLarge, Store, Turn

log = logging.getLogger("xiaobrain.admin")

#: Every call that reads or changes data lives under this prefix, and the
#: token check guards the prefix, so a new route cannot be left open by mistake.
API = "/api"
#: Largest JSON body taken.
MAX_BODY_BYTES = 4 * 1024 * 1024
#: Largest file taken. A PDF is mostly layout and pictures, so it may be far
#: larger than the text in it, which is what the document budget limits.
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
#: Longest text taken for a question, for the speaker to say, and for a memory
#: or a document's name.
MAX_ASK_CHARS = 8000
MAX_SAY_CHARS = 500
MAX_NOTE_CHARS = 1000
#: A browser that keeps its connection open is dropped after this many seconds
#: without a request (the default is an hour).
KEEPALIVE_SECONDS = 75.0
#: Requests under way, so that stopping can wait for them: (task, done).
RUNNING: web.AppKey[set[tuple[asyncio.Task[Any], asyncio.Future[None]]]] = web.AppKey(
    "running", set
)

NOTHING_TO_SAY = (
    "There is nothing in that for a voice to say (marks, a link or an emoji "
    "are left out), so nothing was sent to the speaker."
)
NO_TOKEN = (
    "The admin API is switched off because admin_token is not configured. "
    "Set admin_token in the settings file, or XIAOBRAIN_ADMIN_TOKEN, and restart."
)
BAD_TOKEN = (
    "The admin API is switched off because admin_token is not text. "
    "Put the token in quotes in the settings file, then restart."
)


class ApiError(Exception):
    """A request the API answers with ``status`` and ``{"error": message}``."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _page_policy(page: str) -> str:
    """A Content-Security-Policy that runs the page's own script and nothing else.

    The page shows what people said and what the model answered. It only ever
    inserts that as text, and this keeps it harmless even if that slips one day.
    """

    def source(tag: str) -> str:
        (inline,) = re.findall(rf"<{tag}>(.*?)</{tag}>", page, re.DOTALL)
        digest = hashlib.sha256(inline.encode("utf-8")).digest()
        return f"'sha256-{base64.b64encode(digest).decode()}'"

    return (
        f"default-src 'none'; script-src {source('script')}; "
        f"style-src {source('style')}; connect-src 'self'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    )


PAGE_POLICY = _page_policy(PAGE)


# --- replies and errors ---------------------------------------------------
def _json(
    data: Any, status: int = 200, headers: dict[str, str] | None = None
) -> web.Response:
    """A JSON reply that keeps Chinese readable in ``curl`` output."""
    text = json.dumps(data, ensure_ascii=False, default=str)
    return web.Response(
        # A lone surrogate is not UTF-8, but written as ``\udXXX`` it is JSON.
        body=text.encode("utf-8", "backslashreplace"),
        status=status,
        headers=headers,
        content_type="application/json",
        charset="utf-8",
    )


def _reason(error: BaseException) -> str:
    """The error's message, or its type when it has none (``TimeoutError()``)."""
    return str(error) or type(error).__name__


@web.middleware
async def _errors(request: web.Request, handler: Handler) -> web.StreamResponse:
    """Answer every failure as ``{"error": ...}`` so handlers can simply raise."""
    try:
        return await handler(request)
    except ApiError as error:
        headers = {"WWW-Authenticate": "Bearer"} if error.status == 401 else None
        return _json({"error": error.message}, error.status, headers)
    except LLMError as error:
        return _json({"error": _reason(error)}, 502)
    except web.HTTPException as error:
        if error.status < 400:
            raise
        # aiohttp's own refusals: unknown path, wrong method, body too large.
        # Its default text is "404: Not Found"; the reason alone reads better.
        text = error.text or ""
        message = error.reason if text.startswith(f"{error.status}: ") else text
        allow = error.headers.get("Allow")
        headers = {"Allow": allow} if allow else None
        return _json({"error": message}, error.status, headers)
    except Exception as error:
        log.exception(
            "Admin request %s %r failed", request.method, request.rel_url.raw_path
        )
        return _json({"error": f"Internal error: {_reason(error)}"}, 500)


def _auth(settings: Settings) -> Middleware:
    """Demand the bearer token for everything under ``/api/``."""

    @web.middleware
    async def auth(request: web.Request, handler: Handler) -> web.StreamResponse:
        if request.path.startswith(API + "/"):
            expected = _configured_token(settings)
            header = request.headers.get("Authorization", "")
            scheme, _, supplied = header.partition(" ")
            if scheme.lower() != "bearer" or not supplied.strip():
                raise ApiError(
                    401, "Send the admin token as `Authorization: Bearer <token>`."
                )
            if not _same(supplied.strip(), expected):
                raise ApiError(401, "Wrong admin token.")
        return await handler(request)

    return auth


@web.middleware
async def _as_sent(request: web.Request, handler: Handler) -> web.StreamResponse:
    """Bodies are read as sent. The server does not inflate compressed ones
    (see ``start_admin``): a few kilobytes could expand to gigabytes."""
    encoding = request.headers.get("Content-Encoding", "").strip().lower()
    if encoding not in ("", "identity"):
        raise ApiError(415, "Send the request body uncompressed.")
    return await handler(request)


@web.middleware
async def _track(request: web.Request, handler: Handler) -> web.StreamResponse:
    """Note the request as under way until its handler returns."""
    task = asyncio.current_task()
    assert task is not None
    entry = (task, asyncio.get_running_loop().create_future())
    running = request.app[RUNNING]
    running.add(entry)
    try:
        return await handler(request)
    finally:
        running.discard(entry)
        entry[1].set_result(None)


def _configured_token(settings: Settings) -> str:
    """The token to demand. Without a usable one there is no API at all."""
    token = settings.admin_token
    if not isinstance(token, str):
        # A settings file gives a number for an unquoted 1234 and a boolean
        # for ``off``. Guessing the text that was meant could open the API.
        raise ApiError(403, BAD_TOKEN)
    if not token.strip():
        raise ApiError(403, NO_TOKEN)
    if problem := settings.admin_token_problem:
        raise ApiError(403, f"The admin API is switched off: {problem}, and restart.")
    return token.strip()


def _same(supplied: str, expected: str) -> bool:
    """Compare in constant time.

    ``compare_digest`` only takes ASCII text, so both sides are encoded, and
    with ``surrogatepass`` because a header may carry bytes that are not UTF-8.
    """
    return hmac.compare_digest(
        supplied.encode("utf-8", "surrogatepass"),
        expected.encode("utf-8", "surrogatepass"),
    )


async def _no_store(request: web.Request, response: web.StreamResponse) -> None:
    """Conversations and memory are private: keep replies out of every cache."""
    response.headers.setdefault("Cache-Control", "no-store")
    response.headers.setdefault("X-Content-Type-Options", "nosniff")


class _AccessLog(AbstractAccessLogger):
    """A line in the service log for each API call that changes something or fails.

    That keeps a refused token visible. Reads are left out, and so is everything
    outside the API: the page, the health check a cloud host repeats every few
    seconds, and the probing any public address attracts.
    """

    def log(
        self, request: web.BaseRequest, response: web.StreamResponse, time: float
    ) -> None:
        if not request.path.startswith(API + "/"):
            return
        if request.method != "GET" or response.status >= 400:
            self.logger.info(
                "%s %s %r -> %d in %.0f ms",
                request.remote,
                request.method,
                request.rel_url.raw_path,
                response.status,
                time * 1000,
            )


#: How the server treats connections; ``start_admin`` and the tests use it.
SERVER_OPTIONS: dict[str, Any] = {
    "access_log_class": _AccessLog,
    "access_log": log,
    # Bodies are not inflated: the parser would do that on this loop, for
    # anyone, before the token is looked at.
    "auto_decompress": False,
    "keepalive_timeout": KEEPALIVE_SECONDS,
}


# --- reading requests -----------------------------------------------------
def _megabytes(size: int) -> str:
    return f"{size / (1024 * 1024):g} MB"


async def _body(request: web.Request) -> dict[str, Any]:
    """The body as a JSON object, whatever Content-Type the client claimed."""
    too_large = ApiError(
        413, f"The request is larger than {_megabytes(MAX_BODY_BYTES)}."
    )
    if (request.content_length or 0) > MAX_BODY_BYTES:
        raise too_large
    chunks, size = [], 0
    async for chunk in request.content.iter_any():
        size += len(chunk)
        if size > MAX_BODY_BYTES:
            raise too_large
        chunks.append(chunk)
    try:
        data = json.loads(b"".join(chunks))
    except (ValueError, RecursionError) as error:
        raise ApiError(400, "The request body must be a JSON object.") from error
    if not isinstance(data, dict):
        raise ApiError(400, "The request body must be a JSON object.")
    return data


def _text(data: dict[str, Any], key: str = "text", limit: int = 0) -> str:
    """A required string field, stripped. ``limit`` is its greatest length."""
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ApiError(400, f"`{key}` is required and must be a non-empty string.")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        # Half of an emoji, say. SQLite could not store it.
        raise ApiError(400, f"`{key}` is not valid Unicode text.") from error
    value = value.strip()
    if limit and len(value) > limit:
        raise ApiError(
            413, f"`{key}` is {len(value)} characters long; the most is {limit}."
        )
    return value


def _ident(request: web.Request) -> int:
    raw = request.match_info["id"]
    # Digits only, where int() would also take "+1", " 1" or "1_0"; and short
    # enough to always fit an SQLite integer.
    if not (raw.isascii() and raw.isdigit() and len(raw) <= 18):
        raise ApiError(400, "The id must be a whole number.")
    return int(raw)


def _limit(request: web.Request) -> int:
    raw = request.query.get("limit", "50")
    if not (raw.isascii() and raw.isdigit() and len(raw) <= 3 and 1 <= int(raw) <= 500):
        raise ApiError(400, "`limit` must be a whole number from 1 to 500.")
    return int(raw)


def _as_text(upload: str | bytes | bytearray, max_chars: int) -> str:
    """An upload as text, or a 415 saying why it cannot be read."""
    data = upload.encode() if isinstance(upload, str) else bytes(upload)
    try:
        return document_text(data, max_chars)
    except TooMuchText as error:
        raise ApiError(413, str(error)) from error
    except NotADocument as error:
        raise ApiError(415, str(error)) from error


async def _upload(request: web.Request, max_chars: int) -> tuple[str, str]:
    """Name and text of a multipart upload."""
    too_large = ApiError(
        413,
        f"The file is larger than {_megabytes(MAX_UPLOAD_BYTES)}, the most that "
        "can be uploaded. For a PDF, upload its text instead.",
    )
    if (request.content_length or 0) > MAX_UPLOAD_BYTES:
        raise too_large
    try:
        form = await request.post()
    except web.HTTPRequestEntityTooLarge:
        raise too_large from None
    except web.HTTPException:
        raise
    except UnicodeDecodeError as error:
        raise ApiError(415, NOT_TEXT) from error
    except Exception as error:  # whatever the parser makes of a broken body
        raise ApiError(400, f"Could not read the upload: {_reason(error)}") from error
    upload, name = form.get("file"), form.get("name", "")
    if isinstance(upload, web.FileField):
        name = name or upload.filename
        upload = upload.file.read()
    # Without a file name the part arrives as a plain field, already decoded.
    if not isinstance(upload, (str, bytes, bytearray)) or not isinstance(name, str):
        raise ApiError(
            400, "Send the document as a `file` field, with an optional `name`."
        )
    # Off the event loop: a large PDF takes a while to read, and the same loop
    # is listening to the speaker.
    if len(name) > MAX_NOTE_CHARS:
        raise ApiError(413, f"The name is longer than {MAX_NOTE_CHARS} characters.")
    return name, await asyncio.to_thread(_as_text, upload, max_chars)


# --- what the API returns -------------------------------------------------
def _document(doc: Document, with_text: bool = False) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": doc.id,
        "name": doc.name,
        "added_ms": doc.added_ms,
        "est_tokens": doc.est_tokens,
        "chars": len(doc.text),
    }
    if with_text:
        data["text"] = doc.text
    return data


def _turn(turn: Turn) -> dict[str, Any]:
    return {
        "id": turn.id,
        "session_id": turn.session_id,
        "ts_ms": turn.ts_ms,
        "role": turn.role,
        "text": turn.text,
        "interrupted": bool(turn.meta.get("interrupted")),
    }


class _Admin:
    """The handlers, bound to the parts of the service they manage."""

    def __init__(
        self,
        settings: Settings,
        store: Store,
        brain: Brain,
        speaker: Speaker | None,
        status: Callable[[], dict[str, Any]] | None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.brain = brain
        self.speaker = speaker
        self.engine_status = status
        self._distilling = asyncio.Lock()

    def routes(self) -> list[tuple[str, str, Handler]]:
        """Method, path below ``API`` and handler of every API call."""
        return [
            ("GET", "/status", self.status),
            ("GET", "/documents", self.list_documents),
            ("POST", "/documents", self.put_document),
            ("GET", "/documents/{id}", self.get_document),
            ("DELETE", "/documents/{id}", self.delete_document),
            ("GET", "/memories", self.list_memories),
            ("POST", "/memories", self.add_memory),
            ("POST", "/memories/consolidate", self.consolidate),
            ("PUT", "/memories/{id}", self.update_memory),
            ("DELETE", "/memories/{id}", self.delete_memory),
            ("GET", "/turns", self.list_turns),
            ("GET", "/utterances", self.list_utterances),
            ("POST", "/ask", self.ask),
            ("POST", "/say", self.say),
        ]

    # --- open to anyone -------------------------------------------------
    async def page(self, request: web.Request) -> web.Response:
        return web.Response(
            text=PAGE,
            content_type="text/html",
            headers={"Content-Security-Policy": PAGE_POLICY},
        )

    async def healthz(self, request: web.Request) -> web.Response:
        return _json({"ok": True})

    # --- status ---------------------------------------------------------
    async def status(self, request: web.Request) -> web.Response:
        settings = self.settings
        return _json(
            {
                "provider": settings.provider,
                "model": settings.model,
                "assistant_name": settings.assistant_name,
                "mode": settings.mode,
                "stats": self.store.stats(),
                # Kept apart: both report a ``last_error`` of their own.
                "speaker": self.speaker.describe() if self.speaker else None,
                "engine": self.engine_status() if self.engine_status else None,
            }
        )

    # --- documents ------------------------------------------------------
    async def list_documents(self, request: web.Request) -> web.Response:
        documents = self.store.documents()
        return _json(
            {
                "documents": [_document(doc) for doc in documents],
                "total_tokens": sum(doc.est_tokens for doc in documents),
                "token_budget": self.settings.document_token_budget,
            }
        )

    async def get_document(self, request: web.Request) -> web.Response:
        ident = _ident(request)
        for doc in self.store.documents():
            if doc.id == ident:
                return _json(_document(doc, with_text=True))
        raise ApiError(404, f"There is no document {ident}.")

    async def put_document(self, request: web.Request) -> web.Response:
        if request.content_type == "multipart/form-data":
            # Text with more characters than this is over the budget whatever
            # it says, so reading a PDF can stop there.
            most = 4 * self.settings.document_token_budget + 4
            name, text = await _upload(request, most)
        else:
            data = await _body(request)
            name, text = _text(data, "name", MAX_NOTE_CHARS), _text(data)
        try:
            doc = self.store.put_document(
                name, text, self.settings.document_token_budget
            )
        except DocumentTooLarge as error:
            raise ApiError(413, str(error)) from error
        except ValueError as error:
            raise ApiError(400, str(error)) from error
        return _json(_document(doc))

    async def delete_document(self, request: web.Request) -> web.Response:
        ident = _ident(request)
        if not self.store.remove_document(ident):
            raise ApiError(404, f"There is no document {ident}.")
        return _json({"ok": True})

    # --- memory ---------------------------------------------------------
    def _memory(self, ident: int) -> dict[str, Any]:
        for memory in self.store.memories():
            if memory.id == ident:
                return dataclasses.asdict(memory)
        raise ApiError(404, f"There is no memory {ident}.")

    async def list_memories(self, request: web.Request) -> web.Response:
        return _json(
            {
                "memories": [dataclasses.asdict(m) for m in self.store.memories()],
                # When off, the model is shown none of them.
                "enabled": self.settings.memory_enabled,
            }
        )

    async def add_memory(self, request: web.Request) -> web.Response:
        text = _text(await _body(request), limit=MAX_NOTE_CHARS)
        return _json(self._memory(self.store.add_memory(text, "manual")))

    async def update_memory(self, request: web.Request) -> web.Response:
        ident = _ident(request)
        text = _text(await _body(request), limit=MAX_NOTE_CHARS)
        if not self.store.update_memory(ident, text):
            raise ApiError(404, f"There is no memory {ident}.")
        return _json(self._memory(ident))

    async def delete_memory(self, request: web.Request) -> web.Response:
        ident = _ident(request)
        if not self.store.remove_memory(ident):
            raise ApiError(404, f"There is no memory {ident}.")
        return _json({"ok": True})

    async def consolidate(self, request: web.Request) -> web.Response:
        # One run at a time: two at once would each distill the same sessions
        # and save every new memory twice.
        async with self._distilling:
            # Says what was distilled, what failed (the reason is in the log)
            # and what was left alone because it is still going on.
            return _json(await self.brain.distill(force=True))

    # --- conversation ---------------------------------------------------
    async def list_turns(self, request: web.Request) -> web.Response:
        turns = self.store.recent_turns(_limit(request))
        return _json({"turns": [_turn(turn) for turn in turns]})

    async def list_utterances(self, request: web.Request) -> web.Response:
        return _json({"utterances": self.store.recent_utterances(_limit(request))})

    async def ask(self, request: web.Request) -> web.Response:
        text = _text(await _body(request), limit=MAX_ASK_CHARS)
        return _json({"reply": await self.brain.ask(text, source="admin")})

    async def say(self, request: web.Request) -> web.Response:
        if self.speaker is None:
            raise ApiError(503, "No speaker is attached to this service.")
        text = _text(await _body(request), limit=MAX_SAY_CHARS)
        try:
            said = await self.speaker.say(text)
        except Exception as error:  # this call exists to show such failures
            log.warning("The speaker test failed", exc_info=True)
            raise ApiError(
                502, f"The speaker did not say it: {_reason(error)}"
            ) from error
        if said is False:
            raise ApiError(400, NOTHING_TO_SAY)
        return _json({"ok": True})


def create_app(
    settings: Settings,
    store: Store,
    brain: Brain,
    speaker: Speaker | None = None,
    status: Callable[[], dict[str, Any]] | None = None,
) -> web.Application:
    """Build the admin application.

    ``status`` adds the caller's own facts (the engine's state and last error)
    to ``GET /api/status``; ``speaker`` enables ``POST /api/say``.
    """
    admin = _Admin(settings, store, brain, speaker, status)
    app = web.Application(
        middlewares=[_errors, _auth(settings), _as_sent, _track],
        # The limit for a file upload; JSON bodies have their own in `_body`.
        client_max_size=MAX_UPLOAD_BYTES,
    )
    app[RUNNING] = set()
    app.on_response_prepare.append(_no_store)
    app.router.add_get("/", admin.page)
    app.router.add_get("/healthz", admin.healthz)
    for method, path, handler in admin.routes():
        app.router.add_route(method, API + path, handler)
    return app


async def start_admin(app: web.Application, settings: Settings) -> web.AppRunner:
    """Serve ``app`` on ``admin_host:admin_port``. Port 0 picks a free port.

    Raises ``OSError`` when the address cannot be bound. Stop the server with
    ``await stop_admin(runner)``.
    """
    runner = web.AppRunner(app, shutdown_timeout=1.0, **SERVER_OPTIONS)
    await runner.setup()
    try:
        await web.TCPSite(runner, settings.admin_host, settings.admin_port).start()
    except BaseException:
        await runner.cleanup()
        raise
    host = runner.addresses[0][0]
    log.info(
        "Admin page and API on http://%s:%d",
        f"[{host}]" if ":" in host else host,
        bound_port(runner),
    )
    return runner


async def stop_admin(runner: web.AppRunner, grace: float = 2.0) -> None:
    """Stop serving, and return once no request is running any more.

    Requests under way get ``grace`` seconds to finish and are then cancelled.
    The caller closes the store and the model client next, and a request that
    was still running would be using them.
    """
    for site in list(runner.sites):
        await site.stop()  # nothing new comes in
    entries = list(runner.app[RUNNING])
    try:
        if entries:
            await asyncio.wait([done for _, done in entries], timeout=grace)
    finally:
        # Also when a second stop signal cut that wait short.
        late = []
        for task, done in entries:
            if not done.done():
                task.cancel()
                late.append(done)
        try:
            if late:
                # Bounded as well: a handler that will not stop must not hold
                # up the host's shutdown.
                await asyncio.wait(late, timeout=grace)
        finally:
            await runner.cleanup()


def bound_port(runner: web.AppRunner) -> int:
    """The port actually bound, which is the one to use when ``admin_port`` is 0."""
    return int(runner.addresses[0][1])
