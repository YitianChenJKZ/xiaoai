"""The interface every model backend implements."""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, AsyncIterator, Literal, TypeVar

from pydantic import BaseModel

SchemaT = TypeVar("SchemaT", bound=BaseModel)


@dataclass(frozen=True)
class SystemBlock:
    """One part of the system prompt.

    Blocks are sent in order. ``cache`` marks the end of a stretch that stays the
    same between requests, so the provider can reuse it.
    """

    text: str
    cache: bool = False


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["user", "assistant"]
    text: str


class LLMError(Exception):
    """The model backend could not produce an answer."""


class LLMRefused(LLMError):
    """The provider declined to answer this request."""


class LLM(abc.ABC):
    """A chat model that can stream a spoken reply and fill in a schema."""

    #: Provider id, ``claude`` or ``openai``.
    provider: str
    model: str
    #: Token usage of the most recent request, for logs and cache checks.
    last_usage: dict[str, Any]

    @abc.abstractmethod
    def stream(
        self, system: list[SystemBlock], messages: list[ChatMessage]
    ) -> AsyncIterator[str]:
        """Yield the reply as text deltas. Raises ``LLMRefused`` or ``LLMError``."""

    @abc.abstractmethod
    async def extract(self, system: str, prompt: str, schema: type[SchemaT]) -> SchemaT:
        """Return one validated ``schema`` instance for ``prompt``."""

    @abc.abstractmethod
    async def close(self) -> None: ...
