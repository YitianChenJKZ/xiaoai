"""The brain: answers a question with context and memory, and keeps both up to date."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, AsyncIterator

from pydantic import BaseModel, Field

from xiaobrain.config import Settings
from xiaobrain.llm.base import LLM, ChatMessage, LLMError, LLMRefused, SystemBlock
from xiaobrain.prompt import (
    build_messages,
    build_system,
    get_timezone,
    render_user,
)
from xiaobrain.store import Session, Store, Turn, now_ms
from xiaobrain.text import speech_chunks

log = logging.getLogger("xiaobrain.brain")

CONSOLIDATE_SYSTEM = """\
You maintain the long-term memory of a voice assistant that lives in a home \
smart speaker. After each conversation you decide what is worth carrying into \
future conversations, which may be days or months later.

Save things that will still matter later: who lives in the home and what they \
are called, preferences and dislikes, routines, health or dietary needs they \
mentioned, ongoing projects and plans, commitments with their dates, and \
anything someone explicitly asked the assistant to remember. Turn relative \
dates ("next Friday") into absolute ones using the time tags in the transcript.

Leave out one-off questions and the general knowledge given in reply, small \
talk, anything memory already holds, and your own guesses. The transcript comes \
from speech recognition, so skip fragments that are too garbled to trust.

Write each memory as one self-contained sentence in the language the household \
speaks, so it makes sense without the conversation. Prefer updating an existing \
memory over adding a near-duplicate. Remove a memory when the conversation \
shows it is wrong or out of date, or when someone asked to forget it.

Also write a summary of one or two sentences saying what this conversation was \
about, in the household's language. It is shown to the assistant later as a \
reminder of recent conversations.\
"""


class MemoryEdit(BaseModel):
    id: int = Field(description="Id of the existing memory to rewrite")
    text: str = Field(description="The full replacement sentence")


class MemoryUpdate(BaseModel):
    """What one finished conversation changes in long-term memory."""

    summary: str = Field(description="One or two sentences about the conversation")
    add: list[str] = Field(description="New memories; empty when nothing is new")
    update: list[MemoryEdit] = Field(description="Existing memories to rewrite")
    remove: list[int] = Field(description="Ids of memories to delete")


class Brain:
    def __init__(self, settings: Settings, store: Store, llm: LLM) -> None:
        self.settings = settings
        self.store = store
        self.llm = llm
        self.tz = get_timezone(settings)
        self._failed: dict[int, int] = {}
        #: Sessions with an answer still being spoken; they are not distilled yet.
        self._answering: dict[int, int] = {}
        self._distilling = asyncio.Lock()
        #: Requests the provider declined in a row, per session.
        self._refusals: dict[int, int] = {}

    @property
    def idle_ms(self) -> int:
        return int(self.settings.session_idle_minutes * 60_000)

    def begin(
        self, query: str, ts_ms: int | None = None, source: str = "speaker"
    ) -> PendingReply:
        """Log the question and prepare the model request for it."""
        ts_ms = now_ms() if ts_ms is None else ts_ms
        session_id = self.store.open_session(ts_ms, self.idle_ms)
        question = self.store.add_turn(
            session_id,
            "user",
            query,
            ts_ms,
            {"source": source},
            label="Person",
            tz=self.tz,
        )
        remember = self.settings.memory_enabled
        system = build_system(
            self.settings,
            self.store.documents(),
            self.store.memories() if remember else [],
            (
                self.store.recent_summaries(self.settings.recent_summaries)
                if remember
                else []
            ),
        )
        turns = self.store.session_turns(session_id, self.settings.history_messages)
        self._answering[session_id] = self._answering.get(session_id, 0) + 1
        messages = build_messages(turns, self.tz)
        carried, suspects = _unsettled(turns)
        return PendingReply(
            self, session_id, question, system, messages, carried, suspects
        )

    def _declined(self, pending: PendingReply) -> None:
        """The provider declined ``pending``'s request: do not send it again.

        A declined question that stayed in the conversation would be sent along
        with every later one, and each of those would be declined in turn.
        """
        for turn_id in pending.carried:
            self.store.mark_turn(turn_id, unanswered="refused")
        # Exchanges cut short just before it are not replayed either. Unlike
        # the declined question they stay part of what memory is made from.
        aside = list(pending.suspects)
        count = self._refusals.get(pending.session_id, 0) + 1
        self._refusals[pending.session_id] = count
        if count >= 2:
            # Twice in a row: it is the conversation so far, not the question.
            log.warning(
                "The provider declined twice in a row; the conversation starts "
                "afresh (what was said stays in the log and counts for memory)."
            )
            aside = [turn.id for turn in self.store.session_turns(pending.session_id)]
        for turn_id in aside:
            self.store.mark_turn(turn_id, set_aside=True)

    def _answered(self, session_id: int) -> None:
        left = self._answering.get(session_id, 0) - 1
        if left > 0:
            self._answering[session_id] = left
        else:
            self._answering.pop(session_id, None)

    async def reply(
        self, query: str, ts_ms: int | None = None, source: str = "speaker"
    ) -> AsyncIterator[str]:
        """Answer ``query`` as a stream of pieces, logging whatever was produced."""
        pending = self.begin(query, ts_ms, source)
        failed = ""
        try:
            async for piece in pending.pieces():
                yield piece
        except LLMRefused:
            failed = "refused"
            raise
        except LLMError:
            failed = "failed"
            raise
        finally:
            pending.commit(failed=failed)

    async def ask(self, query: str, source: str = "text") -> str:
        return "".join([piece async for piece in self.reply(query, source=source)])

    # --- long-term memory -----------------------------------------------
    async def consolidate_due(self, force: bool = False) -> int:
        """Distill every session that has gone quiet. Returns how many were done.

        ``force`` also takes sessions that are still within the idle window, but
        never one whose answer is still being spoken.
        """
        return (await self.distill(force))["distilled"]

    async def distill(self, force: bool = False) -> dict[str, Any]:
        """Like ``consolidate_due``, and says what happened to the sessions left.

        ``failed`` counts sessions the model could not distill (the reason is in
        the log); ``in_use`` those left alone because the conversation is still
        going on. Neither is counted while memory is switched off.
        """
        report = {
            "memory_enabled": self.settings.memory_enabled,
            "distilled": 0,
            "failed": 0,
            "in_use": 0,
        }
        if not self.settings.memory_enabled:
            return report  # sessions stay as they are, for the day it is enabled
        async with self._distilling:  # two runs would save each memory twice
            cutoff = now_ms() + 1 if force else now_ms() - self.idle_ms
            for session in self.store.sessions_to_consolidate(cutoff):
                if session.id in self._answering:
                    report["in_use"] += 1
                    continue
                if self._failed.get(session.id, 0) >= 3 and not force:
                    report["failed"] += 1
                    continue
                try:
                    if await self.consolidate(session):
                        report["distilled"] += 1
                    else:
                        report["in_use"] += 1
                except Exception as error:
                    # Counted whatever it is, so one bad session is parked after
                    # three tries instead of being retried forever.
                    report["failed"] += 1
                    self._failed[session.id] = self._failed.get(session.id, 0) + 1
                    if isinstance(error, LLMError):
                        log.warning(
                            "Could not distill session %s: %s", session.id, error
                        )
                    else:
                        log.exception("Could not distill session %s", session.id)
        return report

    async def consolidate(self, session: Session) -> bool:
        """Distill one session. False when it was left for a later run."""
        turns = self.store.session_turns(session.id)
        if not turns:
            self.store.finish_session(session.id, "")
            return True
        existing = self.store.memories()
        known = "\n".join(f"[{m.id}] {m.text}" for m in existing) or "(empty)"
        lines = []
        for turn in turns:
            if turn.meta.get("unanswered"):
                continue
            if turn.role == "user":
                lines.append(f"Person: {render_user(turn.text, turn.ts_ms, self.tz)}")
            else:
                cut = " [interrupted]" if turn.meta.get("interrupted") else ""
                lines.append(f"{self.settings.assistant_name}: {turn.text}{cut}")
        if not lines:
            # Every question failed or was declined: there is nothing to learn,
            # and a summary of nothing would only crowd out the real ones.
            self.store.finish_session(session.id, "")
            return True
        prompt = (
            f"<existing_memory>\n{known}\n</existing_memory>\n\n"
            "<conversation>\n" + "\n".join(lines) + "\n</conversation>\n\n"
            f"Memory currently holds {len(existing)} of at most "
            f"{self.settings.max_memories} entries. If it is near the limit, "
            "merge related entries with `update` and `remove` to make room."
        )
        update = await self.llm.extract(CONSOLIDATE_SYSTEM, prompt, MemoryUpdate)

        latest = self.store.session_turns(session.id, 1)
        if latest and latest[-1].id != turns[-1].id:
            # The household kept talking while the model worked. Closing the
            # session now would leave those turns out of memory for good, so
            # drop this result and let a later run take the whole conversation.
            log.info(
                "Session %s is still active; it will be distilled later", session.id
            )
            return False

        # Memories the owner edited or removed while the model was working
        # are left as the owner made them.
        before = {m.id: (m.updated_ms, m.text) for m in existing}
        now = {m.id: m for m in self.store.memories()}
        untouched = {
            i for i, m in now.items() if before.get(i) == (m.updated_ms, m.text)
        }
        texts = {m.text for m in now.values()}
        for memory_id in update.remove:
            if memory_id in untouched:
                self.store.remove_memory(memory_id)
        for edit in update.update:
            if (
                edit.id in untouched
                and edit.id not in update.remove
                and edit.text.strip()
            ):
                self.store.update_memory(edit.id, edit.text)
        for text in update.add:
            text = text.strip()
            if text and text not in texts:
                self.store.add_memory(text, "auto", session.id)
                texts.add(text)
        self.store.finish_session(session.id, update.summary.strip())
        self._failed.pop(session.id, None)
        log.info(
            "Session %s distilled: +%d ~%d -%d memories",
            session.id,
            len(update.add),
            len(update.update),
            len(update.remove),
        )
        return True

    async def maintain(self, interval: float = 30.0) -> None:
        """Background loop that distills sessions once they go quiet."""
        while True:
            try:
                await self.consolidate_due()
            except Exception:  # keep the loop alive whatever a session contains
                log.exception("Memory maintenance failed")
            await asyncio.sleep(interval)


def _unsettled(turns: list[Turn]) -> tuple[list[int], list[int]]:
    """The turns a refusal of the request built from ``turns`` points at.

    First the questions in the final message: the new one, and any before it
    that never got an answer. Then the exchanges cut short just before those,
    whose answers might have ended in a refusal had they been left to finish.
    """
    carried: list[int] = []
    suspects: list[int] = []
    for turn in reversed(turns):
        if turn.meta.get("unanswered") or turn.meta.get("set_aside"):
            continue
        if turn.role == "user":
            (suspects if suspects else carried).append(turn.id)
        elif turn.meta.get("interrupted"):
            suspects.append(turn.id)
        else:
            break
    return carried, suspects


class PendingReply:
    """One answer in progress.

    Producing the text and logging it are separate steps because the text is
    usually generated faster than it is spoken: only the caller knows how much of
    it a person actually heard before interrupting.
    """

    def __init__(
        self,
        brain: Brain,
        session_id: int,
        question_id: int,
        system: list[SystemBlock],
        messages: list[ChatMessage],
        carried: list[int] | None = None,
        suspects: list[int] | None = None,
    ) -> None:
        self.brain = brain
        self.session_id = session_id
        self.question_id = question_id
        self.system = system
        self.messages = messages
        #: Ids of the questions sent together in the final message, and of the
        #: exchanges cut short just before them (see ``_unsettled``).
        self.carried = carried or [question_id]
        self.suspects = suspects or []
        self.produced: list[str] = []
        self.finished = False
        #: Set when the provider declined, whoever gets to hear of it.
        self.refused = False
        #: Token usage of this reply; empty when the stream never completed.
        self.usage: dict[str, Any] = {}
        self._committed = False

    def set_aside(self) -> None:
        """The person stopped this answer before a word of it was said.

        The questions it was for are not asked again along with the next one.
        They stay in the log and in what memory is made from, so that a
        "记住…" is not lost.
        """
        for turn_id in self.carried:
            self.brain.store.mark_turn(turn_id, set_aside=True)

    async def pieces(self) -> AsyncIterator[str]:
        """The reply, regrouped into pieces that are ready to be spoken."""
        llm = self.brain.llm
        try:
            async for piece in speech_chunks(llm.stream(self.system, self.messages)):
                self.produced.append(piece)
                yield piece
        except LLMRefused:
            # Remembered here because the caller may be cancelled (someone
            # talked over the answer) before it reads the error.
            self.refused = True
            raise
        # Read at once: the backend is shared with memory distillation, whose
        # next request would overwrite it.
        self.usage = dict(llm.last_usage)
        self.finished = True

    def commit(self, heard: str | None = None, failed: str = "") -> None:
        """Write the assistant turn once.

        ``heard`` is what was actually spoken. ``failed`` says why nothing was
        ("refused" or "failed"): such a question is kept in the log but left out
        of later requests, so one declined question cannot make the provider
        decline everything that follows in the conversation.
        """
        if self._committed:
            return
        self._committed = True
        brain = self.brain
        brain._answered(self.session_id)
        if self.refused:
            failed = "refused"
        produced = "".join(self.produced).strip()
        text = produced if heard is None else heard.strip()
        # A declined request is left out of later requests even when part of
        # an answer was spoken before the refusal, and with it every question
        # it carried. A failed one only when nothing was said (what was said
        # is then worth keeping as context).
        dropped = failed if failed == "refused" or not text else ""
        if dropped == "refused":
            brain._declined(self)
        elif dropped:
            brain.store.mark_turn(self.question_id, unanswered=dropped)
        elif self.finished:
            brain._refusals.pop(self.session_id, None)  # the provider answered
        if not text:
            return
        meta = {
            "interrupted": not self.finished or text != produced,
            "model": brain.llm.model,
            "usage": self.usage,
        }
        if dropped:
            meta["unanswered"] = dropped
        brain.store.add_turn(
            self.session_id,
            "assistant",
            text,
            meta=meta,
            label=brain.settings.assistant_name,
            tz=brain.tz,
        )
