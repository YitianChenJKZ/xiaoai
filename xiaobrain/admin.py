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
from xiaobrain.llm.base import LLMError
from xiaobrain.speaker.base import Speaker
from xiaobrain.store import Document, DocumentTooLarge, Store, Turn, now_ms

log = logging.getLogger("xiaobrain.admin")

#: Every call that reads or changes data lives under this prefix, and the
#: token check guards the prefix, so a new route cannot be left open by mistake.
API = "/api"
#: Largest request body taken. Uploads are plain text, so a few MB is plenty.
MAX_BODY_BYTES = 4 * 1024 * 1024

NO_TOKEN = (
    "The admin API is switched off because admin_token is not configured. "
    "Set admin_token in the settings file, or XIAOBRAIN_ADMIN_TOKEN, and restart."
)
BAD_TOKEN = (
    "The admin API is switched off because admin_token is not text. "
    "Put the token in quotes in the settings file, then restart."
)
NOT_TEXT = (
    "Only UTF-8 text can be uploaded, such as .txt, .md, .csv or .json files. "
    "Convert PDFs, Word documents and other formats to plain text first."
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


def _configured_token(settings: Settings) -> str:
    """The token to demand. Without a usable one there is no API at all."""
    token = settings.admin_token
    if not isinstance(token, str):
        # A settings file gives a number for an unquoted 1234 and a boolean
        # for ``off``. Guessing the text that was meant could open the API.
        raise ApiError(403, BAD_TOKEN)
    if not token.strip():
        raise ApiError(403, NO_TOKEN)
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


# --- reading requests -----------------------------------------------------
async def _body(request: web.Request) -> dict[str, Any]:
    """The body as a JSON object, whatever Content-Type the client claimed."""
    try:
        data = json.loads(await request.read())
    except (ValueError, RecursionError) as error:
        raise ApiError(400, "The request body must be a JSON object.") from error
    if not isinstance(data, dict):
        raise ApiError(400, "The request body must be a JSON object.")
    return data


def _text(data: dict[str, Any], key: str = "text") -> str:
    """A required string field, stripped."""
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ApiError(400, f"`{key}` is required and must be a non-empty string.")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        # Half of an emoji, say. SQLite could not store it.
        raise ApiError(400, f"`{key}` is not valid Unicode text.") from error
    return value.strip()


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


def _as_text(upload: str | bytes | bytearray) -> str:
    """An upload as text, or a 415: only UTF-8 is taken."""
    try:
        # ``utf-8-sig`` drops the mark that Windows editors put first.
        text = upload if isinstance(upload, str) else upload.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ApiError(415, NOT_TEXT) from error
    if "\x00" in text:
        # Decodes, but text has no NUL bytes: a binary file, or UTF-16.
        raise ApiError(415, NOT_TEXT)
    return text


async def _upload(request: web.Request) -> tuple[str, str]:
    """Name and text of a multipart upload."""
    try:
        form = await request.post()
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
    return name, _as_text(upload)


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
            name, text = await _upload(request)
        else:
            data = await _body(request)
            name, text = _text(data, "name"), _text(data)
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
        text = _text(await _body(request))
        return _json(self._memory(self.store.add_memory(text, "manual")))

    async def update_memory(self, request: web.Request) -> web.Response:
        ident = _ident(request)
        text = _text(await _body(request))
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
            distilled = await self.brain.consolidate_due(force=True)
        # The brain logs a session it could not distill and moves on, so what
        # is still waiting is the only sign here that the model call failed.
        pending = len(self.store.sessions_to_consolidate(now_ms() + 1))
        return _json({"distilled": distilled, "pending": pending})

    # --- conversation ---------------------------------------------------
    async def list_turns(self, request: web.Request) -> web.Response:
        turns = self.store.recent_turns(_limit(request))
        return _json({"turns": [_turn(turn) for turn in turns]})

    async def list_utterances(self, request: web.Request) -> web.Response:
        return _json({"utterances": self.store.recent_utterances(_limit(request))})

    async def ask(self, request: web.Request) -> web.Response:
        text = _text(await _body(request))
        return _json({"reply": await self.brain.ask(text, source="admin")})

    async def say(self, request: web.Request) -> web.Response:
        if self.speaker is None:
            raise ApiError(503, "No speaker is attached to this service.")
        text = _text(await _body(request))
        try:
            await self.speaker.say(text)
        except Exception as error:  # this call exists to show such failures
            log.warning("The speaker test failed", exc_info=True)
            raise ApiError(
                502, f"The speaker did not say it: {_reason(error)}"
            ) from error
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
        middlewares=[_errors, _auth(settings)], client_max_size=MAX_BODY_BYTES
    )
    app.on_response_prepare.append(_no_store)
    app.router.add_get("/", admin.page)
    app.router.add_get("/healthz", admin.healthz)
    for method, path, handler in admin.routes():
        app.router.add_route(method, API + path, handler)
    return app


async def start_admin(app: web.Application, settings: Settings) -> web.AppRunner:
    """Serve ``app`` on ``admin_host:admin_port``. Port 0 picks a free port.

    Raises ``OSError`` when the address cannot be bound. Stop the server with
    ``await runner.cleanup()``.
    """
    runner = web.AppRunner(app, access_log_class=_AccessLog, access_log=log)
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


def bound_port(runner: web.AppRunner) -> int:
    """The port actually bound, which is the one to use when ``admin_port`` is 0."""
    return int(runner.addresses[0][1])
