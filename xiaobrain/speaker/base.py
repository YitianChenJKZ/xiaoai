"""The interface between the engine and whatever plays the role of the speaker."""

from __future__ import annotations

import abc
import asyncio
from dataclasses import dataclass, field
from typing import Any


class SpeakerError(Exception):
    """The speaker cannot be reached or refused what was asked of it."""


@dataclass(frozen=True)
class Utterance:
    """Something a person said to the speaker."""

    text: str
    ts_ms: int
    #: What the speaker's built-in assistant answered, when known.
    native_answer: str = ""
    #: The built-in assistant did more than answer in words: it started to
    #: play something. Then the utterance was a request to it.
    native_action: bool = False
    raw: dict[str, Any] = field(default_factory=dict, compare=False)


class Speaker(abc.ABC):
    @abc.abstractmethod
    async def start(self) -> None:
        """Connect and get ready to listen."""

    async def wait_to_connect(self, seconds: float) -> None:
        """Wait after a ``start()`` that failed, before the next one. Ends
        sooner when something has changed that makes a new try worthwhile."""
        await asyncio.sleep(seconds)

    @abc.abstractmethod
    async def listen(self) -> Utterance:
        """Wait for the next new utterance."""

    @abc.abstractmethod
    async def say(self, text: str) -> bool | None:
        """Speak ``text`` and return once it has been spoken.

        ``False`` means there was nothing in it to say (for a voice: only a
        link or marks), so that silence is not taken for an answer.
        """

    @abc.abstractmethod
    async def interrupt(self) -> None:
        """Stop whatever the speaker is saying or playing right now."""

    @abc.abstractmethod
    async def wake(self) -> None:
        """Open the microphone for a follow-up, as if the wake word was said."""

    async def hush(self) -> None:
        """Turn the volume down until xiaobrain speaks (`idle_volume`)."""

    async def unhush(self) -> None:
        """Turn it up again, for an answer or for the built-in assistant."""

    @abc.abstractmethod
    async def close(self) -> None: ...

    def describe(self) -> dict[str, Any]:
        """Facts for the status page."""
        return {}
