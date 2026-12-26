"""Turns settings, uploaded documents, memory and history into a model request.

The system prompt is built from most stable to least stable so a provider cache
keeps working: instructions and documents first, then memory, which only changes
when a session is distilled. Anything that changes per request (the time) rides
on the user message instead.
"""

from __future__ import annotations

from datetime import datetime, tzinfo
from zoneinfo import ZoneInfo

from xiaobrain.config import Settings
from xiaobrain.llm.base import ChatMessage, SystemBlock
from xiaobrain.store import Document, Memory, Session, Turn

INSTRUCTIONS = """\
You are {name}, talking with people at home through a Xiaomi smart speaker.

How this works: someone speaks to the speaker, its speech recognition turns that \
into text for you, and your reply is read aloud by a simple text-to-speech voice. \
Nobody sees a screen.

That shapes how to answer:
- Write the way people talk. Plain sentences only: no markdown, bullet lists, \
headings, emoji, code blocks or links, because the voice would read the symbols \
aloud or skip them.
- Keep it short, usually one to three sentences. Give more only when the person \
asks for detail, and for something long offer the gist first and ask if they \
want the rest.
- Reply in the language the person used.
- Speech recognition makes mistakes, especially with names, English words in \
Chinese speech, and homophones. If a request looks garbled, work out what was \
most likely meant; ask a short clarifying question only when you cannot tell.
- Each message from the person starts with a time tag in square brackets. It \
tells you when they spoke. Do not read it back or mention it unless asked \
about the time or date.
- A reply that was cut off because the person started talking again is marked \
with "[interrupted]". Treat it as normal conversation flow.

What you can and cannot do: you cannot switch lights, play music, set alarms or \
control devices. The speaker's built-in assistant handles those commands by \
itself, so if someone asks you for one, say it is best to ask the speaker \
directly. You have no live internet access; say so when a question needs \
current information you do not have.\
"""

MEMORY_ON = """\
Memory: you keep long-term memory between conversations. The "memory" section \
below holds facts you saved earlier and "recent conversations" summarises \
earlier sessions. Use them naturally, as someone who knows this household would, \
without announcing that you are consulting memory. New things worth keeping are \
saved automatically after each conversation, so when someone asks you to \
remember something, just confirm it.\
"""

MEMORY_OFF = """\
Memory: you do not keep anything between conversations. Within this conversation \
you remember what was said; if someone asks you to remember something for later, \
tell them you will not be able to recall it next time.\
"""

DOCUMENTS_INTRO = (
    "The people in this home uploaded the following reference material for you. "
    "Rely on it when it is relevant."
)


def get_timezone(settings: Settings) -> tzinfo | None:
    """The configured zone, or ``None`` for the machine's local zone."""
    return ZoneInfo(settings.timezone) if settings.timezone else None


def time_tag(ts_ms: int, tz: tzinfo | None) -> str:
    when = datetime.fromtimestamp(ts_ms / 1000, tz).astimezone(tz)
    return f"[{when:%Y-%m-%d %H:%M %A}]"


def render_user(text: str, ts_ms: int, tz: tzinfo | None) -> str:
    return f"{time_tag(ts_ms, tz)} {text}"


def build_system(
    settings: Settings,
    documents: list[Document],
    memories: list[Memory],
    summaries: list[Session],
) -> list[SystemBlock]:
    stable = INSTRUCTIONS.format(name=settings.assistant_name)
    stable += "\n\n" + (MEMORY_ON if settings.memory_enabled else MEMORY_OFF)
    if settings.persona:
        stable += f"\n\nAbout you and this household:\n{settings.persona.strip()}"
    if documents:
        parts = [
            f'<document name="{doc.name}">\n{doc.text}\n</document>'
            for doc in documents
        ]
        stable += (
            f"\n\n{DOCUMENTS_INTRO}\n<documents>\n"
            + "\n".join(parts)
            + "\n</documents>"
        )
    blocks = [SystemBlock(stable, cache=True)]
    if not settings.memory_enabled:
        return blocks

    tz = get_timezone(settings)
    remembered = "<memory>\n"
    remembered += (
        "\n".join(f"- {m.text}" for m in memories)
        if memories
        else "(nothing saved yet)"
    )
    remembered += "\n</memory>"
    if summaries:
        remembered += "\n\n<recent_conversations>\n"
        remembered += "\n".join(
            f"- {time_tag(s.started_ms, tz)} {s.summary}" for s in summaries
        )
        remembered += "\n</recent_conversations>"
    blocks.append(SystemBlock(remembered, cache=True))
    return blocks


def build_messages(turns: list[Turn], tz: tzinfo | None) -> list[ChatMessage]:
    """Replay stored turns exactly the same way every time."""
    messages: list[ChatMessage] = []
    for turn in turns:
        if turn.meta.get("unanswered") or turn.meta.get("set_aside"):
            # Declined or failed earlier, or part of a conversation the
            # provider declined to continue: logged, but not sent again.
            continue
        if turn.role == "user":
            text = render_user(turn.text, turn.ts_ms, tz)
        else:
            text = turn.text + (
                " [interrupted]" if turn.meta.get("interrupted") else ""
            )
        if messages and messages[-1].role == turn.role:
            # Two questions in a row (the first answer never started): merge
            # them, since providers expect the roles to alternate.
            messages[-1] = ChatMessage(turn.role, f"{messages[-1].text}\n{text}")
        else:
            messages.append(ChatMessage(turn.role, text))
    while messages and messages[0].role != "user":
        messages.pop(0)
    return messages
