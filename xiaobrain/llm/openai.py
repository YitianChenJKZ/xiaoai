"""OpenAI backend, built on the official OpenAI SDK and its Responses API."""

from __future__ import annotations

import logging
from typing import Any, AsyncIterator

import httpx2
import openai
import pydantic

from xiaobrain.config import Settings
from xiaobrain.llm.base import (
    LLM,
    ChatMessage,
    LLMError,
    LLMRefused,
    SchemaT,
    SystemBlock,
)

log = logging.getLogger("xiaobrain.llm")

#: Output budget for ``extract``, the same as the Claude backend uses. It is kept
#: apart from ``max_tokens`` so that a short budget for spoken replies cannot cut
#: a memory update off; reasoning tokens count against it too.
EXTRACT_MAX_OUTPUT_TOKENS = 16000
#: Stream events that carry the response as it finally stands. The stream is
#: read event by event because the SDK's ``get_final_response()`` only accepts
#: a response that completed, and how the others ended matters here.
FINAL_EVENTS = frozenset(
    {"response.completed", "response.incomplete", "response.failed"}
)
#: Error codes that mean OpenAI turned the request down for its content, as
#: opposed to a malformed request or a fault on its own side.
POLICY_CODES = frozenset({"invalid_prompt", "bio_policy"})
#: Per-request limits for a spoken reply: seconds to connect, and seconds of
#: silence allowed between pieces of the stream.
REPLY_TIMEOUT = openai.Timeout(60.0, connect=10.0)
#: What the SDK's helpers raise when a 200 response is not the API at all.
NOT_THE_API = (
    AssertionError,
    AttributeError,
    TypeError,
    RuntimeError,
    LookupError,
    ValueError,
)


class OpenAILLM(LLM):
    provider = "openai"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = settings.model
        self.memory_model = settings.memory_model or settings.model
        self.last_usage: dict[str, Any] = {}
        options: dict[str, Any] = {}
        if settings.api_key:
            options["api_key"] = settings.api_key
        if settings.api_base:
            options["base_url"] = settings.api_base
        # Without explicit options the SDK reads OPENAI_API_KEY and
        # OPENAI_BASE_URL itself.
        try:
            self.client = openai.AsyncOpenAI(**options)
        except httpx2.InvalidURL:
            # Not chained and not repeated: it may quote part of a password.
            raise LLMError(
                "The model client cannot use an address it was given. Check "
                "`api_base`, OPENAI_BASE_URL and the proxy variables (HTTPS_PROXY, ALL_PROXY)."
            ) from None
        except openai.OpenAIError as error:
            # Unlike Anthropic's, this SDK will not build a client without a key.
            raise LLMError(
                "OpenAI needs an API key. Set OPENAI_API_KEY or `api_key`."
            ) from error

    def _request(
        self, model: str, instructions: str, messages: list[ChatMessage]
    ) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": model,
            "input": [{"role": m.role, "content": m.text} for m in messages],
            # Conversations live in xiaobrain's own database, not at the provider.
            "store": False,
        }
        if instructions:
            # OpenAI caches a repeated prompt prefix by itself, so the blocks
            # need no cache markers; the stable instructions simply come first.
            request["instructions"] = instructions
        effort = self.settings.effort
        if isinstance(effort, str) and effort:
            request["reasoning"] = {"effort": effort}
        return request

    async def stream(
        self, system: list[SystemBlock], messages: list[ChatMessage]
    ) -> AsyncIterator[str]:
        request = self._request(
            self.model, "\n\n".join(block.text for block in system), messages
        )
        request["max_output_tokens"] = self.settings.max_tokens
        final = None
        spoke = False
        events = 0
        try:
            # Someone is waiting in front of a speaker: retry once and give up
            # on a stalled connection, instead of the SDK's patient defaults.
            client = self.client.with_options(max_retries=1, timeout=REPLY_TIMEOUT)
            async with client.responses.stream(**request) as stream:
                async for event in stream:
                    events += 1
                    if event.type == "response.output_text.delta":
                        if event.delta:
                            spoke = True
                            yield event.delta
                    elif event.type in FINAL_EVENTS:
                        final = event.response
                    elif event.type == "error":
                        raise LLMError(
                            "OpenAI reported an error while answering: "
                            + _one_line(event.message)
                        )
        except openai.APIError as error:
            raise _translate(error) from error
        except NOT_THE_API as error:
            raise _not_the_api(error) from error
        if final is None and not events:
            # Not one event: a web page, or a server that speaks something else.
            raise LLMError(NOT_THE_API_HINT + " (no events).")
        if final is None:
            raise LLMError("OpenAI ended the stream before the answer was complete.")
        self.last_usage = _usage(final)
        _raise_for_outcome(final)
        # A response that ran out of output tokens is not an error, the text
        # simply ends there. With no text at all there is nothing to end, and
        # staying silent would pass for an answer.
        if not spoke:
            reason = _incomplete_reason(final) or final.status
            message = f"OpenAI returned no text (reason: {reason})."
            if reason == "max_output_tokens":
                # Usually a reasoning model that spent the whole budget thinking.
                message += " Raise `max_tokens` or lower `effort`."
            raise LLMError(message)

    async def extract(self, system: str, prompt: str, schema: type[SchemaT]) -> SchemaT:
        request = self._request(
            self.memory_model, system, [ChatMessage("user", prompt)]
        )
        request["max_output_tokens"] = EXTRACT_MAX_OUTPUT_TOKENS
        try:
            response = await self.client.responses.parse(**request, text_format=schema)
        except openai.APIError as error:
            raise _translate(error) from error
        except pydantic.ValidationError as error:
            # A reply that was cut off or did not match the schema.
            raise LLMError(
                f"OpenAI returned unusable structured output: {_first_problem(error)}"
            ) from error
        except NOT_THE_API as error:
            raise _not_the_api(error) from error
        self.last_usage = _usage(response)
        _raise_for_outcome(response)
        if response.status == "incomplete":
            raise LLMError(
                "OpenAI stopped before the structured output was complete "
                f"(reason: {_incomplete_reason(response)})"
            )
        if response.output_parsed is None:
            if response.status is None:  # every response of the API has one
                raise LLMError(NOT_THE_API_HINT + " (no status).")
            raise LLMError(f"No structured output (status: {response.status})")
        return response.output_parsed

    async def close(self) -> None:
        await self.client.close()


NOT_THE_API_HINT = "The server did not answer like the OpenAI API; check `api_base`"


def _not_the_api(error: Exception) -> LLMError:
    # The same exception types could also be a mistake in this code, and then
    # the hint below would point the wrong way: `--verbose` shows the traceback.
    log.debug(
        "Unexpected %s while reading the reply", type(error).__name__, exc_info=True
    )
    return LLMError(f"{NOT_THE_API_HINT} ({type(error).__name__}).")


def _one_line(text: object) -> str:
    return " ".join(str(text).split())


def _first_problem(error: pydantic.ValidationError) -> str:
    """The first of pydantic's complaints; its full report runs to many lines."""
    problem = error.errors(include_url=False)[0]
    where = ".".join(str(part) for part in problem["loc"])
    return _one_line(f"{where}: {problem['msg']}" if where else problem["msg"])


def _usage(response: Any) -> dict[str, Any]:
    """Token counts under the names the Claude backend uses for them.

    One difference survives the renaming: OpenAI's ``input_tokens`` already
    includes the tokens read from its cache, Anthropic's does not.
    """
    report: dict[str, Any] = {"served_by": response.model}
    usage = response.usage
    if usage is None:
        return report
    report["input_tokens"] = usage.input_tokens
    report["output_tokens"] = usage.output_tokens
    # Servers that only imitate the API often leave the breakdown out.
    details = getattr(usage, "input_tokens_details", None)
    for name, field in (
        ("cache_read_input_tokens", "cached_tokens"),
        ("cache_creation_input_tokens", "cache_write_tokens"),
    ):
        count = getattr(details, field, None)
        if count is not None:
            report[name] = count
    return report


def _incomplete_reason(response: Any) -> str | None:
    return getattr(response.incomplete_details, "reason", None)


def _refusal(response: Any) -> str | None:
    """The model's own words for declining, when the response is a refusal."""
    for item in response.output or []:
        if item.type != "message":
            continue
        for part in item.content or []:
            if part.type == "refusal":
                return part.refusal or ""
    return None


def _raise_for_outcome(response: Any) -> None:
    """Raise for a response that failed, or that the model or a filter turned down."""
    if response.status == "failed":
        code = getattr(response.error, "code", None)
        message = getattr(response.error, "message", None)
        detail = _one_line(message or code or "no reason given")
        if code in POLICY_CODES:
            raise LLMRefused(f"OpenAI declined this request: {detail}")
        raise LLMError(f"OpenAI could not finish the response: {detail}")
    refusal = _refusal(response)
    if refusal is not None:
        raise LLMRefused(f"OpenAI declined this request: {_one_line(refusal)}")
    if _incomplete_reason(response) == "content_filter":
        raise LLMRefused("OpenAI's content filter cut this response short.")


def _said(error: openai.APIError) -> str:
    """What the server itself said about the error, on one line, if anything."""
    body = error.body
    message = body.get("message") if isinstance(body, dict) else None
    return _one_line(message) if isinstance(message, str) else ""


def _translate(error: openai.APIError) -> LLMError:
    said = _said(error)
    because = f": {said}" if said else "."
    if isinstance(error, openai.AuthenticationError):
        return LLMError(
            "OpenAI rejected the API key. Check OPENAI_API_KEY or `api_key`."
        )
    if isinstance(error, openai.PermissionDeniedError):
        return LLMError(f"OpenAI denied access with this API key{because}")
    if isinstance(error, openai.NotFoundError):
        return LLMError(f"OpenAI does not know this model or endpoint{because}")
    if isinstance(error, openai.RateLimitError):
        if error.code == "insufficient_quota":
            # Also a 429, but waiting does not help: the account has no credit.
            return LLMError(
                "The OpenAI account has no quota left; check its plan and billing."
            )
        return LLMError("OpenAI is rate limiting this key; try again shortly.")
    if isinstance(error, openai.APIStatusError):
        if error.code in POLICY_CODES:
            return LLMRefused(f"OpenAI declined this request{because}")
        return LLMError(f"OpenAI API error {error.status_code}{because}")
    if isinstance(error, openai.APITimeoutError):
        return LLMError("OpenAI did not answer in time.")
    if isinstance(error, openai.APIConnectionError):
        # The SDK's own text is only "Connection error."; its cause says why.
        # Host and port only: an `api_base` may carry a password.
        url = error.request.url
        where = f"{url.host}:{url.port}" if url.port else url.host
        why = _one_line(error.__cause__ or error)
        return LLMError(f"Could not reach the OpenAI API at {where}: {why}")
    return LLMError(f"OpenAI API error: {said or _one_line(error)}")
