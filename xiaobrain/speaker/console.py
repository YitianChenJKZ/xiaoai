"""A stand-in speaker on the terminal, to try the whole loop without hardware."""

from __future__ import annotations

import asyncio
import sys
import threading
import time

from xiaobrain.speaker.base import Speaker, Utterance


class ConsoleSpeaker(Speaker):
    def __init__(self, name: str = "assistant") -> None:
        self.name = name
        self._lines: asyncio.Queue[str | None] = asyncio.Queue()

    async def start(self) -> None:
        print("Type what you would say to the speaker. Ctrl-D to quit.")
        loop = asyncio.get_running_loop()

        def read() -> None:
            for line in sys.stdin:
                loop.call_soon_threadsafe(self._lines.put_nowait, line)
            loop.call_soon_threadsafe(self._lines.put_nowait, None)

        # A daemon thread, so a read blocked on the keyboard never keeps the
        # program alive after Ctrl-C.
        threading.Thread(target=read, daemon=True).start()

    async def listen(self) -> Utterance:
        while True:
            line = await self._lines.get()
            if line is None:
                raise EOFError
            if line.strip():
                return Utterance(line.strip(), int(time.time() * 1000))

    async def say(self, text: str) -> bool:
        print(f"{self.name}: {text}", flush=True)
        return True

    async def interrupt(self) -> None:
        pass

    async def wake(self) -> None:
        pass

    async def close(self) -> None:
        pass
