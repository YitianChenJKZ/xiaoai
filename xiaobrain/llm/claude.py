"""Claude backend, built on the official Anthropic SDK."""

from __future__ import annotations

from typing import Any, AsyncIterator

import anthropic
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

#: Models whose safety classifiers can decline a request and that accept a
#: server-side retry on another model. Other models reject the parameter.
FALLBACK_MODELS = frozenset(
    {
        "claude-fable-5-2",
        "claude-fable-5-1",
        "claude-opus-5-6",
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-sonnet-5-6",
        "claude-sonnet-5-5",
    }
)
FALLBACK_BETA = "server-side-fallback-2026-07-01"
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
        if self.settings.fallbacks and self.model in FALLBACK_MODELS:
            return self.client.beta.messages.stream(
                **request, betas=[FALLBACK_BETA], fallbacks="default"
            )
        return self.client.messages.stream(**request)

    async def stream(
        self, system: list[SystemBlock], messages: list[ChatMessage]
    ) -> AsyncIterator[str]:
        try:
            async with self._stream_manager(system, messages) as stream:
                async for text in stream.text_stream:
                    yield text
                final = await stream.get_final_message()
        except anthropic.APIError as error:
            raise _translate(error) from error
        self.last_usage = _usage(final)
        if final.stop_reason == "refusal":
            category = getattr(final.stop_details, "category", None)
            raise LLMRefused(f"Claude declined this request (category: {category})")
        if final.stop_reason == "max_tokens" and not any(
            block.type == "text" and block.text.strip() for block in final.content
        ):
            # Thinking used the whole budget; staying silent would pass for an answer.
            raise LLMError(
                "Claude ran out of output tokens before saying anything. "
                "Raise `max_tokens` or lower `effort`."
            )

    async def extract(self, system: str, prompt: str, schema: type[SchemaT]) -> SchemaT:
        request: dict[str, Any] = {
            "model": self.memory_model,
            "max_tokens": 16000,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "output_format": schema,
        }
        if config := self._output_config():
            request["output_config"] = config
        try:
            response = await self.client.messages.parse(**request)
        except anthropic.APIError as error:
            raise _translate(error) from error
        except (pydantic.ValidationError, ValueError) as error:
            # A reply that was cut off or did not match the schema.
            raise LLMError(f"Claude returned unusable structured output: {error}")
        self.last_usage = _usage(response)
        if response.stop_reason != "end_turn" or response.parsed_output is None:
            raise LLMError(
                f"No structured output (stop reason: {response.stop_reason})"
            )
        return response.parsed_output

    async def close(self) -> None:
        await self.client.close()


def _can_authenticate(client: anthropic.AsyncAnthropic) -> bool:
    """Whether the SDK found a key, a token or a login profile to send."""
    return client.credentials is not None or any(
        value and name.lower() in ("authorization", "x-api-key")
        for name, value in client.default_headers.items()
    )


def _usage(message: Any) -> dict[str, Any]:
    usage = message.usage
    return {
        "served_by": message.model,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cache_read_input_tokens": usage.cache_read_input_tokens or 0,
        "cache_creation_input_tokens": usage.cache_creation_input_tokens or 0,
    }


def _translate(error: anthropic.APIError) -> LLMError:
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
