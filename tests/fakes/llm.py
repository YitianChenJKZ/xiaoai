"""Fake LLM HTTP servers for tests.

Two small aiohttp servers that speak just enough of the Anthropic Messages API
and the OpenAI Responses API for the official SDKs to run against them over real
HTTP, streaming included. They listen on 127.0.0.1, on a port the system picks
unless one is given, and never call out themselves.

A test scripts the answers with ``reply(body, headers)``, which returns either
the assistant text or a dict that picks another outcome, and reads what the SDK
sent from ``server.requests``. Keys both servers understand:

``text``          the assistant text
``deltas``        the exact pieces to stream it in (default: a few characters each)
``delay``         seconds to wait before each piece, for a slow model
``model``         the model named in the answer (default: the requested one)
``usage``         token counts in the provider's wire format, laid over the defaults
``status``        an HTTP status of 400 or more: answer with an API error instead
``error``         fields of the provider's error object, for ``status``
``headers``       extra response headers, e.g. ``{"x-should-retry": "false"}``
``stream_error``  error fields to send as an in-stream error event after the pieces
``disconnect``    true to drop the connection part way through the answer
``events``        the exact server-sent events to stream instead, as ``(name, payload)``
``raw``           a body sent as it is with status 200, by a server that is not the
                  API at all (``content_type`` says what it claims to be: ``text/html``)

Each server documents the keys only it understands.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping, NamedTuple, Self

from aiohttp import web
from multidict import CIMultiDict

Reply = str | dict[str, Any]
ReplyFn = Callable[[dict[str, Any], Mapping[str, str]], Reply | Awaitable[Reply]]
#: A server-sent event: its name and its JSON payload.
Event = tuple[str, dict[str, Any]]


class RecordedRequest(NamedTuple):
    """One request exactly as the SDK sent it. Header lookup ignores case."""

    headers: CIMultiDict[str]
    body: dict[str, Any]


@dataclass(frozen=True)
class Turn:
    """One request together with the scripted answer to it."""

    number: int
    body: dict[str, Any]
    reply: dict[str, Any]
    pieces: list[str]

    @property
    def text(self) -> str:
        return "".join(self.pieces)

    @property
    def model(self) -> str:
        return self.reply.get("model") or self.body.get("model") or "fake-model"


def split_text(text: str, size: int) -> list[str]:
    """Cut ``text`` into pieces of ``size`` characters, the way a model streams."""
    size = max(size, 1)
    return [text[i : i + size] for i in range(0, len(text), size)]


def last_user_text(items: Any) -> str:
    """Text of the newest user message in an Anthropic or OpenAI message list."""
    if isinstance(items, str):
        return items
    for item in reversed(items or []):
        if not isinstance(item, dict) or item.get("role") != "user":
            continue
        content = item.get("content")
        if isinstance(content, str):
            return content
        parts = [p.get("text", "") for p in content or [] if isinstance(p, dict)]
        return "".join(parts)
    return ""


class FakeLLMServer:
    """What both fakes share: lifecycle, the request log and scripted replies."""

    #: The one endpoint the fake implements.
    path = ""
    #: The part of ``path`` the provider's SDK expects inside ``base_url``.
    base_path = ""
    #: Response header the provider's SDK reads the request id from.
    request_id_header = "request-id"

    def __init__(
        self,
        reply: ReplyFn | Reply | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        chunk_size: int = 4,
    ) -> None:
        #: Scripts the answers. A callable, or one fixed reply; ``None`` echoes.
        #: May be replaced between requests.
        self.reply = reply
        #: Every request to ``path``, oldest first.
        self.requests: list[RecordedRequest] = []
        #: Characters per streamed piece when a reply has no ``deltas``.
        self.chunk_size = chunk_size
        self._host = host
        self._port = port
        self._runner: web.AppRunner | None = None

    # --- lifecycle ------------------------------------------------------
    async def start(self) -> None:
        if self._runner is not None:
            raise RuntimeError("the fake server is already running")
        app = web.Application()
        app.router.add_post(self.path, self._handle)
        app.router.add_route("*", "/{tail:.*}", self._unknown)
        # Cancel a handler when its client goes away and do not wait for one
        # at shutdown, so a slow or stuck answer cannot hold up a test.
        runner = web.AppRunner(
            app, access_log=None, handler_cancellation=True, shutdown_timeout=0.1
        )
        await runner.setup()
        await web.TCPSite(runner, self._host, self._port).start()
        self._runner = runner

    async def stop(self) -> None:
        runner, self._runner = self._runner, None
        if runner is not None:
            await runner.cleanup()

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.stop()

    @property
    def base_url(self) -> str:
        """The address to give the provider's SDK client as ``base_url``."""
        if self._runner is None:
            raise RuntimeError("the fake server is not running; call start() first")
        host, port = self._runner.addresses[0][:2]
        return f"http://{host}:{port}{self.base_path}"

    # --- what a provider defines ----------------------------------------
    def default_reply(self, body: dict[str, Any], headers: Mapping[str, str]) -> Reply:
        """The answer when no reply is scripted: a deterministic echo."""
        raise NotImplementedError

    def _final(self, turn: Turn) -> dict[str, Any]:
        """The JSON body of a complete, non-streamed answer."""
        raise NotImplementedError

    def _head(self, turn: Turn) -> list[Event]:
        """Events that open a streamed answer."""
        raise NotImplementedError

    def _delta(self, turn: Turn, piece: str) -> Event:
        """The event that carries one piece of text."""
        raise NotImplementedError

    def _tail(self, turn: Turn) -> list[Event]:
        """Events that finish a streamed answer."""
        raise NotImplementedError

    def _stream_error(self, error: dict[str, Any]) -> Event:
        """The provider's in-stream error event."""
        raise NotImplementedError

    def _error(self, status: int, error: dict[str, Any], rid: str) -> dict[str, Any]:
        """The JSON body of an API error with HTTP ``status``."""
        raise NotImplementedError

    def _encode(self, name: str, data: dict[str, Any], index: int) -> bytes:
        """One server-sent event; ``index`` is its position in the response."""
        payload = json.dumps(data, ensure_ascii=False)
        return f"event: {name}\ndata: {payload}\n\n".encode()

    # --- request handling -----------------------------------------------
    async def _handle(self, request: web.Request) -> web.StreamResponse:
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            error = {"message": "The request body is not a JSON object."}
            return web.json_response(self._error(400, error, "req_fake"), status=400)
        recorded = RecordedRequest(CIMultiDict(request.headers), body)
        self.requests.append(recorded)
        # Numbered only now, so two requests that overlap still get their own.
        number = len(self.requests)
        rid = f"req_fake_{number:04d}"
        try:
            reply = await self._scripted(recorded)
        except Exception as problem:
            # A broken script should fail its test at once and say why, not
            # turn into a bare 500 that the SDK patiently retries.
            error = {"message": f"The fake's reply script failed: {problem!r}"}
            return web.json_response(
                self._error(500, error, rid),
                status=500,
                headers={"x-should-retry": "false"},
            )
        headers = {self.request_id_header: rid, **reply.get("headers", {})}

        status = reply.get("status", 200)
        if status >= 400:
            error = self._error(status, reply.get("error") or {}, rid)
            return web.json_response(error, status=status, headers=headers)

        if "raw" in reply:
            raw = reply["raw"]
            return web.Response(
                body=raw.encode() if isinstance(raw, str) else raw,
                content_type=reply.get("content_type", "text/html"),
                headers=headers,
            )
        turn = Turn(number, body, reply, self._pieces(reply))
        if body.get("stream"):
            return await self._stream(request, turn, headers)
        if reply.get("disconnect"):
            # Half a body and then nothing: a connection lost in mid-answer.
            payload = json.dumps(self._final(turn)).encode()
            response = web.StreamResponse(
                headers={**headers, "Content-Type": "application/json"}
            )
            await response.prepare(request)
            await response.write(payload[: len(payload) // 2])
            self._drop(request)
            return response
        return web.json_response(self._final(turn), headers=headers)

    async def _scripted(self, recorded: RecordedRequest) -> dict[str, Any]:
        reply = self.default_reply if self.reply is None else self.reply
        if callable(reply):
            reply = reply(recorded.body, recorded.headers)
            if inspect.isawaitable(reply):
                reply = await reply
        if isinstance(reply, str):
            return {"text": reply}
        if not isinstance(reply, dict):
            kind = type(reply).__name__
            raise TypeError(f"a reply must be a str or a dict, not {kind}")
        if not isinstance(reply.get("status", 200), int):
            # Easily mistaken for the status of an OpenAI response.
            raise TypeError(f"`status` is an HTTP status, not {reply['status']!r}")
        return reply

    def _pieces(self, reply: dict[str, Any]) -> list[str]:
        if "deltas" in reply:
            return [piece for piece in reply["deltas"] if piece]
        return split_text(self._spoken(reply), self.chunk_size)

    def _spoken(self, reply: dict[str, Any]) -> str:
        """The text of ``reply`` that is streamed piece by piece."""
        return reply.get("text") or ""

    async def _stream(
        self, request: web.Request, turn: Turn, headers: dict[str, str]
    ) -> web.StreamResponse:
        response = web.StreamResponse(
            headers={
                **headers,
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
            }
        )
        await response.prepare(request)
        sent = 0

        async def send(event: Event) -> None:
            nonlocal sent
            await response.write(self._encode(*event, sent))
            sent += 1

        if "events" in turn.reply:
            for name, data in turn.reply["events"]:
                await send((name, data))
            await response.write_eof()
            return response
        for event in self._head(turn):
            await send(event)
        delay = turn.reply.get("delay", 0)
        for piece in turn.pieces:
            if delay:
                await asyncio.sleep(delay)
            await send(self._delta(turn, piece))
        if turn.reply.get("disconnect"):
            self._drop(request)
            return response
        if "stream_error" in turn.reply:
            await send(self._stream_error(turn.reply["stream_error"] or {}))
        else:
            for event in self._tail(turn):
                await send(event)
        await response.write_eof()
        return response

    @staticmethod
    def _drop(request: web.Request) -> None:
        """Close the socket without finishing the HTTP response."""
        if request.transport is not None:
            request.transport.close()

    async def _unknown(self, request: web.Request) -> web.Response:
        rid = "req_fake_unknown"
        error = {"message": f"Unknown endpoint: {request.method} {request.path}"}
        return web.json_response(self._error(404, error, rid), status=404)


class FakeAnthropic(FakeLLMServer):
    """The Anthropic Messages API: ``POST /v1/messages``, streamed or not.

    Keys of its own: ``stop_reason`` (default ``end_turn``), ``stop_details``
    and ``stop_sequence``. A refusal is ``{"stop_reason": "refusal",
    "stop_details": {"type": "refusal", "category": "cyber"}}``, with or without
    ``text`` produced before it. Without text the answer has no content block.
    ``content`` gives the content blocks of an answer that is not streamed, in
    place of the single text block.
    """

    path = "/v1/messages"

    ERROR_TYPES = {
        400: "invalid_request_error",
        401: "authentication_error",
        402: "billing_error",
        403: "permission_error",
        404: "not_found_error",
        429: "rate_limit_error",
        500: "api_error",
        504: "timeout_error",
        529: "overloaded_error",
    }

    def default_reply(self, body: dict[str, Any], headers: Mapping[str, str]) -> Reply:
        return f"echo: {last_user_text(body.get('messages'))}"

    def _usage(self, turn: Turn) -> dict[str, Any]:
        return {
            "input_tokens": 10,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens": 5,
            **(turn.reply.get("usage") or {}),
        }

    def _stop(self, turn: Turn) -> dict[str, Any]:
        return {
            "stop_reason": turn.reply.get("stop_reason", "end_turn"),
            "stop_sequence": turn.reply.get("stop_sequence"),
            "stop_details": turn.reply.get("stop_details"),
        }

    def _message(self, turn: Turn, **fields: Any) -> dict[str, Any]:
        return {
            "id": f"msg_fake_{turn.number:04d}",
            "type": "message",
            "role": "assistant",
            "model": turn.model,
            **fields,
        }

    def _final(self, turn: Turn) -> dict[str, Any]:
        content = [{"type": "text", "text": turn.text}] if turn.text else []
        content = turn.reply.get("content", content)
        return self._message(
            turn, content=content, **self._stop(turn), usage=self._usage(turn)
        )

    def _head(self, turn: Turn) -> list[Event]:
        # As the real API does, the first event carries the input counts and
        # the final output count only arrives with ``message_delta``.
        message = self._message(
            turn,
            content=[],
            stop_reason=None,
            stop_sequence=None,
            usage={**self._usage(turn), "output_tokens": 1},
        )
        events: list[Event] = [
            ("message_start", {"type": "message_start", "message": message}),
            ("ping", {"type": "ping"}),
        ]
        if turn.pieces:
            start = {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            }
            events.append(("content_block_start", start))
        return events

    def _delta(self, turn: Turn, piece: str) -> Event:
        delta = {"type": "text_delta", "text": piece}
        data = {"type": "content_block_delta", "index": 0, "delta": delta}
        return "content_block_delta", data

    def _tail(self, turn: Turn) -> list[Event]:
        events: list[Event] = []
        if turn.pieces:
            stop = {"type": "content_block_stop", "index": 0}
            events.append(("content_block_stop", stop))
        delta = {
            "type": "message_delta",
            "delta": self._stop(turn),
            "usage": self._usage(turn),
        }
        events.append(("message_delta", delta))
        events.append(("message_stop", {"type": "message_stop"}))
        return events

    def _stream_error(self, error: dict[str, Any]) -> Event:
        error = {"type": "overloaded_error", "message": "Overloaded", **error}
        return "error", {"type": "error", "error": error}

    def _error(self, status: int, error: dict[str, Any], rid: str) -> dict[str, Any]:
        fallback = "api_error" if status >= 500 else "invalid_request_error"
        kind = self.ERROR_TYPES.get(status, fallback)
        error = {"type": kind, "message": f"fake {kind}", **error}
        return {"type": "error", "error": error, "request_id": rid}


class FakeOpenAI(FakeLLMServer):
    """The OpenAI Responses API: ``POST /v1/responses``, streamed or not.

    Keys of its own: ``refusal`` (the model declines with this text instead of
    answering), ``incomplete`` (a reason such as ``max_output_tokens``: the
    answer stops after ``text``) and ``failed`` (fields of an error object: the
    response fails after ``text``). ``usage`` may be ``None`` for a response
    that reports no usage, as a failed one does unless told otherwise. Without
    text or refusal the output has no message.

    A request that sets ``reasoning.effort`` gets a reasoning item ahead of the
    message, as reasoning models send.
    """

    path = "/v1/responses"
    base_path = "/v1"
    request_id_header = "x-request-id"

    ERRORS = {
        400: ("invalid_request_error", None),
        401: ("invalid_request_error", "invalid_api_key"),
        403: ("invalid_request_error", "unsupported_country_region_territory"),
        404: ("invalid_request_error", "model_not_found"),
        429: ("requests", "rate_limit_exceeded"),
        500: ("server_error", None),
    }

    def default_reply(self, body: dict[str, Any], headers: Mapping[str, str]) -> Reply:
        return f"echo: {last_user_text(body.get('input'))}"

    def _spoken(self, reply: dict[str, Any]) -> str:
        return reply.get("refusal") or reply.get("text") or ""

    def _encode(self, name: str, data: dict[str, Any], index: int) -> bytes:
        return super()._encode(name, {**data, "sequence_number": index}, index)

    # --- the pieces a response is made of -------------------------------
    @staticmethod
    def _status(turn: Turn) -> str:
        if "failed" in turn.reply:
            return "failed"
        return "incomplete" if "incomplete" in turn.reply else "completed"

    @staticmethod
    def _reasoning(turn: Turn) -> list[dict[str, Any]]:
        if not (turn.body.get("reasoning") or {}).get("effort"):
            return []
        return [
            {"id": f"rs_fake_{turn.number:04d}", "type": "reasoning", "summary": []}
        ]

    def _part(self, turn: Turn, text: str) -> dict[str, Any]:
        if "refusal" in turn.reply:
            return {"type": "refusal", "refusal": text}
        return {"type": "output_text", "text": text, "annotations": []}

    def _item(self, turn: Turn, *, done: bool) -> dict[str, Any]:
        finished = "completed" if self._status(turn) == "completed" else "incomplete"
        return {
            "id": f"msg_fake_{turn.number:04d}",
            "type": "message",
            "role": "assistant",
            "status": finished if done else "in_progress",
            "content": [self._part(turn, turn.text)] if done else [],
        }

    def _usage(self, turn: Turn) -> dict[str, Any] | None:
        # A response that failed reports no usage unless the script gives one.
        unreported = None if "failed" in turn.reply else {}
        override = turn.reply.get("usage", unreported)
        if override is None:
            return None
        usage = {
            "input_tokens": 10,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 5,
            "output_tokens_details": {"reasoning_tokens": 0},
            **override,
        }
        usage.setdefault("total_tokens", usage["input_tokens"] + usage["output_tokens"])
        return usage

    def _response(self, turn: Turn, *, done: bool) -> dict[str, Any]:
        body, reply = turn.body, turn.reply
        status = self._status(turn) if done else "in_progress"
        output = self._reasoning(turn) if done else []
        if done and turn.pieces:
            output.append(self._item(turn, done=True))
        error = None
        if status == "failed":
            fields = reply["failed"] or {}
            error = {"code": "server_error", "message": "fake failure", **fields}
        return {
            "id": f"resp_fake_{turn.number:04d}",
            "object": "response",
            "created_at": 1_700_000_000 + turn.number,
            "status": status,
            "background": False,
            "error": error,
            "incomplete_details": (
                {"reason": reply["incomplete"]} if status == "incomplete" else None
            ),
            "instructions": body.get("instructions"),
            "max_output_tokens": body.get("max_output_tokens"),
            "metadata": {},
            "model": turn.model,
            "output": output,
            "parallel_tool_calls": True,
            "previous_response_id": None,
            "reasoning": {
                "effort": (body.get("reasoning") or {}).get("effort"),
                "summary": None,
            },
            "store": body.get("store", True),
            "temperature": 1.0,
            "text": body.get("text") or {"format": {"type": "text"}},
            "tool_choice": "auto",
            "tools": [],
            "top_p": 1.0,
            "truncation": "disabled",
            "usage": self._usage(turn) if done else None,
            "user": None,
        }

    # --- wire formats ---------------------------------------------------
    def _final(self, turn: Turn) -> dict[str, Any]:
        return self._response(turn, done=True)

    def _where(self, turn: Turn) -> dict[str, Any]:
        """The fields that place an event inside the message item."""
        return {
            "item_id": f"msg_fake_{turn.number:04d}",
            "output_index": len(self._reasoning(turn)),
            "content_index": 0,
        }

    def _head(self, turn: Turn) -> list[Event]:
        started = self._response(turn, done=False)
        events: list[Event] = [
            ("response.created", {"type": "response.created", "response": started}),
            (
                "response.in_progress",
                {"type": "response.in_progress", "response": started},
            ),
        ]
        for index, item in enumerate(self._reasoning(turn)):
            for step in ("added", "done"):
                name = f"response.output_item.{step}"
                events.append(
                    (name, {"type": name, "output_index": index, "item": item})
                )
        if turn.pieces:
            where = self._where(turn)
            added = {
                "type": "response.output_item.added",
                "output_index": where["output_index"],
                "item": self._item(turn, done=False),
            }
            part = {
                "type": "response.content_part.added",
                **where,
                "part": self._part(turn, ""),
            }
            events.append(("response.output_item.added", added))
            events.append(("response.content_part.added", part))
        return events

    def _delta(self, turn: Turn, piece: str) -> Event:
        if "refusal" in turn.reply:
            name = "response.refusal.delta"
            return name, {"type": name, **self._where(turn), "delta": piece}
        name = "response.output_text.delta"
        data = {"type": name, **self._where(turn), "delta": piece, "logprobs": []}
        return name, data

    def _tail(self, turn: Turn) -> list[Event]:
        events: list[Event] = []
        if turn.pieces:
            where = self._where(turn)
            if "refusal" in turn.reply:
                name = "response.refusal.done"
                done = {"type": name, **where, "refusal": turn.text}
            else:
                name = "response.output_text.done"
                done = {"type": name, **where, "text": turn.text, "logprobs": []}
            part = {
                "type": "response.content_part.done",
                **where,
                "part": self._part(turn, turn.text),
            }
            item = {
                "type": "response.output_item.done",
                "output_index": where["output_index"],
                "item": self._item(turn, done=True),
            }
            events.append((name, done))
            events.append(("response.content_part.done", part))
            events.append(("response.output_item.done", item))
        last = f"response.{self._status(turn)}"
        events.append((last, {"type": last, "response": self._final(turn)}))
        return events

    def _stream_error(self, error: dict[str, Any]) -> Event:
        data = {
            "type": "error",
            "code": "server_error",
            "message": "fake stream error",
            "param": None,
            **error,
        }
        return "error", data

    def _error(self, status: int, error: dict[str, Any], rid: str) -> dict[str, Any]:
        fallback = "server_error" if status >= 500 else "invalid_request_error"
        kind, code = self.ERRORS.get(status, (fallback, None))
        fields = {"message": f"fake {code or kind}", "type": kind, "param": None}
        return {"error": {**fields, "code": code, **error}}
