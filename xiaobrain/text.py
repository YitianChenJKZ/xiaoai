"""Text helpers: speech chunking, cleaning text for a TTS engine, rough estimates."""

from __future__ import annotations

import re
from typing import AsyncIterator

_HARD_STOPS = "。？！；!?;\n"
_SOFT_STOPS = "，,、：:"
#: A clause this long is spoken even without sentence punctuation.
_SOFT_LIMIT = 60

_CJK = re.compile(r"[\u2e80-\u9fff\uf900-\ufaff\uff00-\uffef\u3000-\u303f]")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)\s]+\)")
# Only characters a URL can contain, so Chinese text right after one survives.
_URL = re.compile(r"https?://[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+")
_BOLD = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1")
_EMPHASIS = re.compile(r"(?<![\w*])\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?![\w*])")
_STRIKE = re.compile(r"~~(?=\S)(.+?)(?<=\S)~~")
_CODE = re.compile(r"`{1,3}([^`]*)`{1,3}")
_HEADING = re.compile(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+")
_QUOTE = re.compile(r"(?m)^[ \t]{0,3}>[ \t]?")
_LIST_MARK = re.compile(r"(?m)^[ \t]*(?:[-+*•]|\d+[.)])[ \t]+")
_TABLE_ROW = re.compile(r"(?m)^[ \t]*\|.*\|[ \t]*$")
_SPACES = re.compile(r"[ \t\r\f\v]+")
# Symbols between two numbers are read as words, never dropped: "8~10" must
# not become "810".
_BETWEEN_NUMBERS = (
    (re.compile(r"(?<=\d)\s*[~～]\s*(?=\d)"), "到", " to "),
    (re.compile(r"(?<=\d)\s*[*×]\s*(?=\d)"), "乘以", " times "),
    (re.compile(r"(?<=\d)\s*>\s*(?=\d)"), "大于", " is greater than "),
    (re.compile(r"(?<=\d)\s*<\s*(?=\d)"), "小于", " is less than "),
)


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
        for index in range(len(buffer) - 1, 0, -1):
            if buffer[index] not in _SOFT_STOPS:
                continue
            inside_number = (
                buffer[index - 1].isdigit()
                and index + 1 < len(buffer)
                and buffer[index + 1].isdigit()
            )
            if not inside_number:  # "1,000" and "3:30" stay in one piece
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
    """Rewrite text so a TTS engine reads it well: no markdown marks, no links."""
    chinese = bool(_CJK.search(text))
    text = _MD_LINK.sub(r"\1", text)
    text = _URL.sub("", text)
    for pattern, zh, en in _BETWEEN_NUMBERS:
        text = pattern.sub(zh if chinese else en, text)
    text = _TABLE_ROW.sub(
        lambda row: row.group().strip(" \t|").replace("|", "，"), text
    )
    text = _HEADING.sub("", text)
    text = _QUOTE.sub("", text)
    text = _LIST_MARK.sub("", text)
    text = _BOLD.sub(r"\2", text)
    text = _EMPHASIS.sub(r"\1", text)
    text = _STRIKE.sub(r"\1", text)
    text = _CODE.sub(r"\1", text)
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
