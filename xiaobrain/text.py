"""Text helpers: speech chunking, cleaning text for a TTS engine, rough estimates."""

from __future__ import annotations

import re
from typing import AsyncIterator

_HARD_STOPS = "。？！；!?;\n"
_SOFT_STOPS = "，,、：:"
#: A clause this long is spoken even without sentence punctuation.
_SOFT_LIMIT = 60

_CJK = re.compile(r"[\u2e80-\u9fff\uf900-\ufaff\uff00-\uffef\u3000-\u303f]")
_MD_LINK = re.compile(r"\[([^\]]+)\]\((?:[^)]+)\)")
_URL = re.compile(r"https?://\S+")
_MD_MARKS = re.compile(r"[*_`#~>|]+")
_LIST_MARK = re.compile(r"(?m)^\s*(?:[-+•]|\d+[.)])\s+")
_SPACES = re.compile(r"[ \t\r\f\v]+")


def _cut_point(buffer: str) -> int:
    """Index just after the last place where ``buffer`` can be cut for speech."""
    for index in range(len(buffer) - 1, -1, -1):
        char = buffer[index]
        if char in _HARD_STOPS:
            return index + 1
        if char == "." and index + 1 < len(buffer) and buffer[index + 1].isspace():
            # A full stop followed by a space ends a sentence; "3.14" does not.
            return index + 1
    if len(buffer) >= _SOFT_LIMIT:
        for index in range(len(buffer) - 1, -1, -1):
            if buffer[index] in _SOFT_STOPS:
                return index + 1
    return 0


async def speech_chunks(deltas: AsyncIterator[str]) -> AsyncIterator[str]:
    """Regroup streamed text deltas into pieces that end at a natural pause."""
    buffer = ""
    async for delta in deltas:
        buffer += delta
        cut = _cut_point(buffer)
        if cut:
            piece, buffer = buffer[:cut], buffer[cut:]
            if piece.strip():
                yield piece
    if buffer.strip():
        yield buffer


def for_speech(text: str) -> str:
    """Remove what a TTS engine would read aloud badly (markdown, links)."""
    text = _MD_LINK.sub(r"\1", text)
    text = _URL.sub("", text)
    text = _LIST_MARK.sub("", text)
    text = _MD_MARKS.sub("", text)
    text = re.sub(r"\s*\n+\s*", "，", text.strip())
    text = _SPACES.sub(" ", text)
    return re.sub(r"，{2,}", "，", text).strip("， ")


def speech_seconds(text: str) -> float:
    """Rough time the speaker's built-in TTS needs to say ``text``."""
    cjk = len(_CJK.findall(text))
    other = len(re.sub(r"\s+", "", _CJK.sub("", text)))
    return cjk / 4.5 + other / 14.0


def estimate_tokens(text: str) -> int:
    """Cheap token estimate, good enough for budgeting uploaded documents."""
    cjk = len(_CJK.findall(text))
    return cjk + (len(text) - cjk + 3) // 4
