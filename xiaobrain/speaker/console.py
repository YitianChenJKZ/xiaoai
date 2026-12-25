"""A stand-in speaker on the terminal, to try the whole loop without hardware."""

from __future__ import annotations

import asyncio
import sys
import time

from xiaobrain.speaker.base import Speaker, Utterance


class ConsoleSpeaker(Speaker):
    def __init__(self, name: str = "assistant") -> None:
        self.name = name

    async def start(self) -> None:
        print("Type what you would say to the speaker. Ctrl-D to quit.")

    async def listen(self) -> Utterance:
        loop = asyncio.get_running_loop()
        while True:
            line = await loop.run_in_executor(None, sys.stdin.readline)
            if not line:
                raise EOFError
            if line.strip():
                return Utterance(line.strip(), int(time.time() * 1000))

    async def say(self, text: str) -> None:
        print(f"{self.name}: {text}", flush=True)

    async def interrupt(self) -> None:
        pass

    async def wake(self) -> None:
        pass

    async def close(self) -> None:
        pass
