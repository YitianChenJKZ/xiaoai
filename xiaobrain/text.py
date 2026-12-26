"""Text helpers: speech chunking, cleaning text for a TTS engine, rough estimates."""

from __future__ import annotations

import re
from typing import AsyncIterator

_HARD_STOPS = "。？！；\n"
#: ASCII marks end a sentence too, unless they sit inside a URL or a query string.
_ASCII_STOPS = "!?;"
_SOFT_STOPS = "，,、：:"
#: A clause this long is spoken even without sentence punctuation.
_SOFT_LIMIT = 60
#: Nothing longer than this is handed to the speaker in one piece.
_HARD_LIMIT = 240

_CJK = re.compile(r"[\u2e80-\u9fff\uf900-\ufaff\uff00-\uffef\u3000-\u303f]")
_CJK_RUN = re.compile(_CJK.pattern + "+")
# Every pattern below is bounded so that no input, however odd, takes more than
# linear time: this runs on the loop that is listening to the speaker.
_MD_LINK = re.compile(r"\[([^\]\n]{1,200})\]\([^)\s]{1,2000}\)")
# Only characters a URL can contain, so Chinese text right after one survives.
_URL = re.compile(r"https?://[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+")
_BOLD = re.compile(r"(\*\*|__)(?=\S)(.{1,300}?)(?<=\S)\1")
# A CJK character next to the star is fine ("重点是*这个*词"); a letter, digit
# or another star is not ("3*4", "a*b", "**").
_EMPHASIS = re.compile(
    r"(?<![A-Za-z0-9*])\*(?=[^\s*])(.{1,300}?)(?<=[^\s*])\*(?![A-Za-z0-9*])"
)
_STRIKE = re.compile(r"~~(?=\S)(.{1,300}?)(?<=\S)~~")
_CODE = re.compile(r"`{1,3}([^`\n]{0,2000})`{1,3}")
_HEADING = re.compile(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+")
_QUOTE = re.compile(r"(?m)^[ \t]{0,3}>[ \t]?")
_LIST_MARK = re.compile(r"(?m)^[ \t]*[-+*•][ \t]+")
#: "1. " at the start of a line. The number is kept and read with a pause:
#: it may number a step, or be the answer itself ("1969. Apollo 11 landed").
_NUMBERED = re.compile(r"(?m)^[ \t]*(\d+)[.)][ \t]+")
#: The same inside a line: "三个建议：1. 多喝水；2. 多运动".
_NUMBERED_INLINE = re.compile(r"(?<=[\s：:；;，,。！？!?、])(\d{1,2})[.)][ \t]{1,3}")
_SPACES = re.compile(r"[ \t\r\f\v]+")
# Symbols between two numbers are read as words, never dropped: "8~10" must
# not become "810". Only on one line: "2\n* 3" is a list, not a product.
_BETWEEN_NUMBERS = (
    (re.compile(r"(?<=\d)[ \t]{0,3}[~～][ \t]{0,3}(?=\d)"), "到", " to "),
    (re.compile(r"(?<=\d)[ \t]{0,3}[*×][ \t]{0,3}(?=\d)"), "乘以", " times "),
    (re.compile(r"(?<=\d)[ \t]{0,3}>[ \t]{0,3}(?=\d)"), "大于", " is greater than "),
    (re.compile(r"(?<=\d)[ \t]{0,3}<[ \t]{0,3}(?=\d)"), "小于", " is less than "),
)
_URL_TAIL = "=&%/#-_."
#: Marks after which a line break needs no pause of its own.
_PAUSES = "，。？！；：、,.!?;:…"


_SCHEMES = ("http", "https")


def _in_url(buffer: str, index: int) -> bool:
    """Whether the character at ``index`` belongs to a URL."""
    # Up to index + 3, so that the colon of "https://" itself counts.
    start = buffer.rfind("://", 0, index + 3)
    if start < 0:
        return False
    match = None
    for match in _URL.finditer(buffer, max(0, start - 5)):
        if match.start() <= index < match.end():
            return True
        if match.start() > index:
            break
    return False


def _numbers_an_item(buffer: str, index: int) -> bool:
    """Whether the full stop at ``index`` follows the "1" or "a" of a list.

    A line that starts "1. 先烧水", and "我有三个建议：1. 多喝水；2. 多运动":
    cut there, the number would be said by itself, a breath away from its
    item. After a word of a sentence the number ends it ("The answer is 5."),
    and so does a year ("…in 1969. Then…").
    """
    line = buffer[buffer.rfind("\n", 0, index) + 1 : index]
    if line.strip().isdigit():
        return True  # the line begins with it, whatever its length
    start = index
    while start > 0 and index - start < 3 and _word_char(buffer[start - 1]):
        start -= 1
    token = buffer[start:index]
    short = (token.isdigit() and len(token) <= 2) or (
        len(token) == 1 and token.isalpha()
    )
    before = buffer[start - 1] if start else ""
    if not short or _word_char(before) or (before and before in ".,"):
        return False  # a longer number or word, or the end of "3.14"
    lead = buffer[:start].rstrip(" \t")[-1:]
    # After a clause mark or Chinese text it numbers what follows.
    return not _word_char(lead)


def _word_char(char: str) -> bool:
    return bool(char) and char.isascii() and char.isalnum()


def _ends_sentence(buffer: str, index: int) -> bool:
    char = buffer[index]
    if char in _HARD_STOPS:
        return True
    following = buffer[index + 1] if index + 1 < len(buffer) else ""
    if char == ".":
        # A full stop followed by a space ends a sentence; "3.14" does not,
        # and neither does the "1." that numbers a list item.
        if not following.isspace():
            return False
        return not _numbers_an_item(buffer, index)
    if char in _ASCII_STOPS:
        if following and (following.isascii() and following.isalnum()):
            return False  # "a?b=1": a query string, not a question
        if following in _URL_TAIL and following:
            return False
        return not _in_url(buffer, index)
    return False


def _cut_point(buffer: str) -> int:
    """Index just after the last place where ``buffer`` can be cut for speech."""
    for index in range(len(buffer) - 1, -1, -1):
        if _ends_sentence(buffer, index):
            return index + 1
    if len(buffer) >= _SOFT_LIMIT:
        for index in range(len(buffer) - 1, 0, -1):
            if buffer[index] not in _SOFT_STOPS:
                continue
            if buffer[index - 1].isdigit():
                # "1,000" and "3:30" stay in one piece. At the very end of the
                # buffer the rest of the number may still be on its way.
                if index + 1 == len(buffer) or buffer[index + 1].isdigit():
                    continue
            if buffer[index] == ":" and buffer[:index].lower().endswith(_SCHEMES):
                # The colon of "https://", whether or not the slashes have
                # arrived yet: cut there, the rest is a link nobody recognises
                # and it would be read out.
                continue
            if not _in_url(buffer, index):
                return index + 1
    if len(buffer) >= _HARD_LIMIT:
        # No punctuation at all: break at a space, or just break.
        space = buffer.rfind(" ", _SOFT_LIMIT, _HARD_LIMIT)
        return space + 1 if space > 0 else _HARD_LIMIT
    return 0


async def speech_chunks(deltas: AsyncIterator[str]) -> AsyncIterator[str]:
    """Regroup streamed text deltas into pieces that end at a natural pause.

    No piece is longer than ``_HARD_LIMIT``, however the text arrives: a
    gateway that does not stream delivers a whole reply as one delta, and the
    speaker cannot be asked to say all of it in one go.
    """
    buffer = ""
    async for delta in deltas:
        buffer += delta
        while cut := _cut_point(buffer[:_HARD_LIMIT]):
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
    text = _HEADING.sub("", text)
    text = _QUOTE.sub("", text)
    text = _LIST_MARK.sub("", text)
    text = _BOLD.sub(r"\2", text)
    text = _NUMBERED.sub(r"\1，", text)
    text = _NUMBERED_INLINE.sub(r"\1，", text)
    text = _EMPHASIS.sub(r"\1", text)
    text = _STRIKE.sub(r"\1", text)
    text = _CODE.sub(r"\1", text)
    # Line by line rather than one pattern over the whole text, which would
    # take quadratic time on a long run of spaces. A line break is a pause,
    # unless the line already ends in one.
    spoken = ""
    for line in filter(None, map(_spoken_line, text.splitlines())):
        if spoken and spoken[-1] not in _PAUSES:
            spoken += "，"
        elif spoken and not chinese:
            spoken += " "
        spoken += line
    text = spoken
    text = re.sub(r"[ ]?，[ ]?", "，", text) if chinese else text.replace("，", ", ")
    text = re.sub(r"(，){2,}", "，", text).strip("，, ")
    # Marks alone ("……", "？", an emoji, a stray closing quote) are not speech.
    return text if any(map(str.isalnum, text)) else ""


def _spoken_line(line: str) -> str:
    line = _SPACES.sub(" ", line).strip()
    if line.startswith("|") or line.endswith("|"):
        if "-" in line and not line.strip("|:- "):
            return ""  # the row of dashes under a table header says nothing
        line = "，".join(cell.strip() for cell in line.strip("|").split("|"))
    elif line and not line.strip("-=_* "):
        return ""  # a horizontal rule
    return line


def speech_seconds(text: str) -> float:
    """Rough time the speaker's built-in TTS needs to say ``text``."""
    rest = _CJK.sub("", text)
    cjk = len(text) - len(rest)
    other = len(re.sub(r"\s+", "", rest))
    return cjk / 4.5 + other / 14.0


def said_by_then(text: str, seconds: float) -> str:
    """The sentences of ``text`` a voice had begun ``seconds`` after it was
    told to say it: what the person who talked over it can have heard."""
    said = ""
    for sentence in re.findall(r"[^。！？!?\n]{0,400}(?:[。！？!?\n]+|$|(?=.))", text):
        if said and speech_seconds(said) > seconds:
            break
        said += sentence
    return said


def estimate_tokens(text: str) -> int:
    """Cheap token estimate, good enough for budgeting uploaded documents."""
    # Counted run by run, without a list or a copy: this runs on megabytes.
    cjk = sum(run.end() - run.start() for run in _CJK_RUN.finditer(text))
    return cjk + (len(text) - cjk + 3) // 4
