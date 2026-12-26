"""Claude backend, built on the official Anthropic SDK."""

from __future__ import annotations

import logging
from typing import Any, AsyncIterator

import anthropic
import httpx2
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

#: Models that take a server-side retry on another model when their safety
#: classifiers decline a request (the provider's documented list). A dated
#: variant of one of them counts as well.
FALLBACK_MODELS = frozenset(
    {
        "claude-fable-5-2",
        "claude-mythos-5-2",
        "claude-fable-5-1",
        "claude-mythos-5-1",
        "claude-fable-5",
        "claude-opus-5-6",
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-sonnet-5-6",
        "claude-sonnet-5-5",
    }
)
FALLBACK_BETA = "server-side-fallback-2026-07-01"
#: Per-request limits for a spoken reply: seconds to connect, and seconds of
#: silence allowed between pieces of the stream.
REPLY_TIMEOUT = anthropic.Timeout(60.0, connect=10.0)
#: What the SDK's helpers raise when a 200 response is not the API at all, such
#: as a login page from a proxy or a captive portal.
NOT_THE_API = (
    AssertionError,
    AttributeError,
    TypeError,
    RuntimeError,
    LookupError,
    ValueError,
)
CACHE = {"type": "ephemeral"}


class ClaudeLLM(LLM):
    provider = "claude"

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
        # Without explicit options the SDK resolves credentials itself
        # (ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN, or an `ant auth login` profile).
        try:
            self.client = anthropic.AsyncAnthropic(**options)
        except httpx2.InvalidURL:
            # Not chained and not repeated: it may quote part of a password.
            raise LLMError(
                "The model client cannot use an address it was given. Check "
                "`api_base`, ANTHROPIC_BASE_URL and the proxy variables (HTTPS_PROXY, ALL_PROXY)."
            ) from None
        except anthropic.AnthropicError as error:
            raise LLMError(
                f"Claude credentials could not be loaded: {error}"
            ) from error
        if not _can_authenticate(self.client):
            # The SDK only notices per request, and then with a TypeError.
            raise LLMError(
                "Claude needs an API key. Set ANTHROPIC_API_KEY or `api_key`."
            )

    def _output_config(self) -> dict[str, Any]:
        return {"effort": self.settings.effort} if self.settings.effort else {}

    def _stream_manager(
        self, system: list[SystemBlock], messages: list[ChatMessage]
    ) -> Any:
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.settings.max_tokens,
            "system": [
                {
                    "type": "text",
                    "text": block.text,
                    **({"cache_control": CACHE} if block.cache else {}),
                }
                for block in system
            ],
            "messages": [{"role": m.role, "content": m.text} for m in messages],
            # Also cache up to the newest message, so a follow-up within a few
            # minutes re-reads the conversation so far at the cached rate.
            "cache_control": CACHE,
        }
        if config := self._output_config():
            request["output_config"] = config
        # Someone is waiting in front of a speaker: retry once and give up on a
        # stalled connection, instead of the SDK's patient defaults.
        client = self.client.with_options(max_retries=1, timeout=REPLY_TIMEOUT)
        if self._falls_back(self.model):
            return client.beta.messages.stream(
                **request, betas=[FALLBACK_BETA], fallbacks="default"
            )
        return client.messages.stream(**request)

    def _falls_back(self, model: str) -> bool:
        return self.settings.fallbacks and any(
            model == name or model.startswith(name + "-") for name in FALLBACK_MODELS
        )

    async def stream(
        self, system: list[SystemBlock], messages: list[ChatMessage]
    ) -> AsyncIterator[str]:
        said = False
        try:
            async with self._stream_manager(system, messages) as stream:
                # When a fallback model takes over part way, it continues from
                # the text already streamed: nothing is withdrawn, so every
                # piece is passed on as it comes.
                async for text in stream.text_stream:
                    said = said or bool(text.strip())
                    yield text
                final = await stream.get_final_message()
        except anthropic.AnthropicError as error:
            raise _translate(error) from error
        except NOT_THE_API as error:
            raise _not_the_api(error) from error
        self.last_usage = _usage(final)
        reason = final.stop_reason
        if reason == "refusal":
            category = getattr(final.stop_details, "category", None)
            raise LLMRefused(f"Claude declined this request (category: {category})")
        if reason is None:
            raise LLMError("Claude's answer was cut off before it was complete.")
        if not said:
            # Staying silent would pass for an answer.
            hint = (
                " Thinking used the whole output budget: raise `max_tokens` or "
                "lower `effort`."
                if reason == "max_tokens"
                else ""
            )
            raise LLMError(f"Claude returned no text (stop reason: {reason}).{hint}")

    async def extract(self, system: str, prompt: str, schema: type[SchemaT]) -> SchemaT:
        # The schema is sent as the output format and the answer is validated
        # here, after a look at the stop reason: a request declined part way
        # leaves half a JSON document, which is a refusal, not bad output.
        output_format = {
            "type": "json_schema",
            "schema": anthropic.transform_schema(schema),
        }
        request: dict[str, Any] = {
            "model": self.memory_model,
            "max_tokens": 16000,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": {**self._output_config(), "format": output_format},
        }
        try:
            if self._falls_back(self.memory_model):
                # Background work needs its own fallback: a conversation the
                # first model declines to read would never become memory.
                response = await self.client.beta.messages.create(
                    **request, betas=[FALLBACK_BETA], fallbacks="default"
                )
            else:
                response = await self.client.messages.create(**request)
            self.last_usage = _usage(response)
            reason = response.stop_reason
            # The answer is the last text block (thinking and the mark of a
            # fallback hand-over may come before it).
            texts = [b.text for b in response.content if b.type == "text"]
            text = texts[-1] if texts else ""
        except anthropic.AnthropicError as error:
            raise _translate(error) from error
        except NOT_THE_API as error:
            raise _not_the_api(error) from error
        if reason == "refusal":
            category = getattr(response.stop_details, "category", None)
            raise LLMRefused(f"Claude declined this request (category: {category})")
        if reason != "end_turn" or not text.strip():
            raise LLMError(f"No structured output (stop reason: {reason})")
        try:
            return schema.model_validate_json(text)
        except pydantic.ValidationError as error:
            problem = error.errors()[0]
            where = ".".join(str(part) for part in problem["loc"]) or "the answer"
            raise LLMError(
                f"Claude returned unusable structured output: {where}: "
                f"{problem['msg']}"
            ) from error

    async def close(self) -> None:
        await self.client.close()


def _can_authenticate(client: anthropic.AsyncAnthropic) -> bool:
    """Whether the SDK found a key, a token or a login profile to send."""
    return client.credentials is not None or any(
        value and name.lower() in ("authorization", "x-api-key")
        for name, value in client.default_headers.items()
    )


def _served_by(message: Any) -> str:
    """The model that wrote the answer.

    After a hand-over part way through a stream the message still carries the
    name of the model that began it; the last ``fallback`` block says who took
    over.
    """
    for block in reversed(message.content):
        if block.type == "fallback":
            return block.to.model
    return message.model


def _usage(message: Any) -> dict[str, Any]:
    usage = message.usage
    return {
        "served_by": _served_by(message),
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cache_read_input_tokens": usage.cache_read_input_tokens or 0,
        "cache_creation_input_tokens": usage.cache_creation_input_tokens or 0,
    }


def _not_the_api(error: Exception) -> LLMError:
    # The same exception types could also be a mistake in this code, and then
    # the hint below would point the wrong way: `--verbose` shows the traceback.
    log.debug(
        "Unexpected %s while reading the reply", type(error).__name__, exc_info=True
    )
    return LLMError(
        "The server did not answer like the Claude API; check `api_base` "
        f"({type(error).__name__})."
    )


def _translate(error: anthropic.AnthropicError) -> LLMError:
    if not isinstance(error, anthropic.APIError):
        # Credentials that could not be loaded or refreshed at request time.
        return LLMError(
            f"Claude credentials stopped working ({error}). Run `ant auth login` "
            "again or set ANTHROPIC_API_KEY."
        )
    if isinstance(error, anthropic.AuthenticationError):
        return LLMError(
            "Claude rejected the API key. Check ANTHROPIC_API_KEY or `api_key`."
        )
    if isinstance(error, anthropic.PermissionDeniedError):
        return LLMError(f"This API key may not use the model: {error.message}")
    if isinstance(error, anthropic.NotFoundError):
        return LLMError(f"Claude does not know this model or endpoint: {error.message}")
    if isinstance(error, anthropic.RateLimitError):
        return LLMError("Claude is rate limiting this key; try again shortly.")
    if isinstance(error, anthropic.APIStatusError):
        return LLMError(f"Claude API error {error.status_code}: {error.message}")
    if isinstance(error, anthropic.APIConnectionError):
        return LLMError(f"Could not reach the Claude API: {error}")
    return LLMError(f"Claude API error: {error}")
