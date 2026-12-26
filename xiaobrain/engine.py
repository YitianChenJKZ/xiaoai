"""The loop: hear, decide who answers, ask the model, speak."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from contextlib import suppress
from typing import Any

from xiaobrain.brain import Brain, PendingReply
from xiaobrain.config import FOLLOW_UP, PIECE_REQUEST, TELLING, Settings
from xiaobrain.llm.base import LLMError, LLMRefused
from xiaobrain.speaker.base import Speaker, SpeakerError, Utterance
from xiaobrain.store import Store
from xiaobrain.text import said_by_then

log = logging.getLogger("xiaobrain.engine")

#: Sentences that queued up while the speaker was busy are spoken together, up
#: to about this many characters, so the voice does not pause between each.
MERGE_CHARS = 300
#: How long the first words wait for the rest of the reply. Between two calls
#: to the speaker there are seconds of silence, so a reply that is complete a
#: moment later is better said in one go.
GATHER_SECONDS = 2.5
#: How long to keep silencing the built-in assistant while the model thinks.
MUTE_SECONDS = 8.0
#: For this long after the model told something on request, "another one" and
#: the like ask it for more, whatever the built-in assistant makes of the words.
FOLLOW_UP_SECONDS = 60.0
#: Marks at the end of an utterance that say nothing about who it is for.
END_MARKS = "，。！？,.!?～~… "
#: The same between the wake word or a keyword and the rest.
BREAKS = END_MARKS + "、：:；;"
_CJK = re.compile(r"[\u4e00-\u9fff]")

ROUTE_MODEL = "model"
ROUTE_NATIVE = "native"
ROUTE_IGNORE = "ignore"


class _Outbox:
    """Hands reply pieces from the model to the voice, merging what piles up."""

    def __init__(self) -> None:
        self._items: list[str] = []
        self._done = False
        self._error: BaseException | None = None
        self._event = asyncio.Event()

    def put(self, text: str) -> None:
        self._items.append(text)
        self._event.set()

    def finish(self, error: BaseException | None = None) -> None:
        self._done, self._error = True, error
        self._event.set()

    async def ready(self) -> None:
        """Wait for the first text, or for the end without any."""
        while not self._items and not self._done:
            self._event.clear()
            await self._event.wait()

    async def gather(self, seconds: float) -> None:
        """Wait until the reply is complete, or there is a full piece of it."""
        deadline = time.monotonic() + seconds
        while not self._done and sum(map(len, self._items)) < MERGE_CHARS:
            left = deadline - time.monotonic()
            if left <= 0:
                return
            self._event.clear()
            with suppress(TimeoutError):
                await asyncio.wait_for(self._event.wait(), left)

    async def take(self) -> str | None:
        """The next text to speak, or ``None`` when the reply is complete."""
        while not self._items:
            if self._done:
                if self._error:
                    raise self._error
                return None
            self._event.clear()
            await self._event.wait()
        text = self._items.pop(0)
        while self._items and len(text) + len(self._items[0]) <= MERGE_CHARS:
            text += self._items.pop(0)
        return text


class Engine:
    def __init__(
        self, settings: Settings, store: Store, brain: Brain, speaker: Speaker
    ) -> None:
        self.settings = settings
        self.store = store
        self.brain = brain
        self.speaker = speaker
        self._native = [re.compile(p, re.IGNORECASE) for p in settings.native_patterns]
        # Wording that is for the model whatever the speaker went on to play.
        self._telling = re.compile(TELLING, re.IGNORECASE)
        self._follow_up = re.compile(FOLLOW_UP)
        self._piece = re.compile(PIECE_REQUEST, re.IGNORECASE)
        self._answer: asyncio.Task[None] | None = None
        #: Held while an utterance is being dealt with, so `idle` sees the answer
        #: it started and not the one it replaced.
        self._handling = asyncio.Lock()
        #: Log entries of answers that are still being written.
        self._closing: set[asyncio.Future[None]] = set()
        #: Until when (monotonic) "another one" means another one from the
        #: model, and whether the answer under way is to a request for a piece.
        self._more_until = 0.0
        self._telling_now = False
        #: Set while an answer is being stopped for an utterance that is the
        #: speaker's: the person did not ask for something else, but for quiet.
        self._cut_for_speaker = False
        self.started_ms = 0
        self.answered = 0
        self.state = "starting"
        self.last_error = ""

    # --- routing --------------------------------------------------------
    def route(self, text: str) -> tuple[str, str]:
        """Decide who answers ``text``: the model, the built-in assistant, or nobody."""
        route, query, _ = self._route(text)
        return route, query

    def _route(self, text: str) -> tuple[str, str, bool]:
        """The route, the question, and whether it was addressed to the model."""
        settings = self.settings
        query = text.strip()
        bare = query.strip(BREAKS)
        if not bare or bare == settings.wake_word:
            # Also what our own wake-up command shows up as.
            return ROUTE_IGNORE, "", False
        if query.startswith(settings.wake_word):
            query = query[len(settings.wake_word) :].lstrip(BREAKS)
        if settings.mode == "keyword":
            lowered = query.lower()
            for keyword in sorted(settings.keywords, key=len, reverse=True):
                if lowered.startswith(keyword.lower()):
                    query = query[len(keyword) :].lstrip(BREAKS)
                    break
            else:
                return ROUTE_NATIVE, query, False
            if not query:
                return ROUTE_IGNORE, "", False
        plain = query.rstrip(END_MARKS)
        if any(pattern.search(plain) for pattern in self._native):
            # A device command stays one even after a polite keyword.
            return ROUTE_NATIVE, query, True
        return ROUTE_MODEL, query, True

    # --- main loop ------------------------------------------------------
    async def run(self) -> None:
        maintenance = asyncio.create_task(self.brain.maintain())
        try:
            await self._connect()
            self.started_ms = int(time.time() * 1000)
            while True:
                try:
                    utterance = await self.speaker.listen()
                except EOFError:
                    # The speaker has nothing more to say (a terminal closed).
                    await self.idle()
                    return
                await self.handle(utterance)
        finally:
            self.state = "stopped"
            await self.shutdown(maintenance)
            # However it ends, the speaker is not left turned down.
            await self._settled(self.speaker.unhush())

    async def shutdown(self, *others: asyncio.Task[Any]) -> None:
        """Stop the answer in progress and ``others``, and wait for all of them.

        This runs while the caller is itself being cancelled, so it must not
        give up half-way: a task left running would use the store and the model
        client after they are closed.
        """
        tasks = [task for task in (self._answer, *others) if task is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self._closing:  # an answer cancelled twice leaves its log entry here
            await asyncio.gather(*self._closing, return_exceptions=True)
        self._answer = None

    async def _connect(self) -> None:
        """Connect to the speaker, retrying so a cloud host can show why it waits."""
        delay = 30.0
        while True:
            try:
                await self.speaker.start()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self.state, self.last_error = "waiting for speaker", str(error)
                log.error(
                    "Cannot reach the speaker: %s. Retrying in %ds.", error, delay
                )
                await self.speaker.wait_to_connect(delay)
                delay = min(delay * 2, 900.0)
            else:
                self.state, self.last_error = "listening", ""
                await self.speaker.hush()
                return

    async def handle(self, utterance: Utterance) -> None:
        async with self._handling:
            route, query, addressed = self._route(utterance.text)
            plain = query.rstrip(END_MARKS)
            why = ""
            more = (
                # In keyword mode only what was addressed to the model.
                addressed
                and bool(self._follow_up.search(plain))
                and self._after_a_piece()
            )
            if more:
                # "再来一首" after the poem the model recited asks for another
                # poem, although the same words skip a song while music plays
                # (a command to the speaker ends this).
                if route == ROUTE_NATIVE:
                    why = " (after what the model has just told)"
                route = ROUTE_MODEL
            elif (
                route == ROUTE_MODEL
                and utterance.native_action
                and self.settings.native_actions
                and not self._telling.search(plain)
            ):
                # No pattern knew the wording, but the built-in assistant has
                # started to play something for it: a bare title ("小猪佩奇",
                # "十万个为什么"), "再来一个" while music plays, "有什么好听的
                # 歌". Answering would pause that and say it cannot be done.
                # A request to tell or explain something ("讲个故事", which the
                # built-in assistant answers with a recording) is the model's.
                route = ROUTE_NATIVE
                why = " (the speaker has started to play something for it)"
            self.store.log_utterance(
                utterance.ts_ms,
                utterance.text,
                utterance.native_answer,
                route,
                utterance.raw,
            )
            late = max(0.0, time.time() - utterance.ts_ms / 1000)
            log.info("Heard %r -> %s%s (%.1f s old)", utterance.text, route, why, late)
            if route == ROUTE_IGNORE:
                return
            # Anything a person says ends the answer in progress.
            self._cut_for_speaker = route == ROUTE_NATIVE
            try:
                await self._stop(self._answer)
            finally:
                self._cut_for_speaker = False
            self._answer = None
            if route == ROUTE_MODEL:
                piece = more or bool(self._piece.search(plain))
                self._telling_now = piece
                self._answer = asyncio.create_task(self._respond(query, piece))
                # Let it log the question before anything can cancel it: two
                # utterances that arrive in one poll are handled back to back,
                # and the first would otherwise never be part of the
                # conversation.
                await asyncio.sleep(0)
            else:
                # The speaker has the floor: what follows is about what it does.
                self._more_until = 0.0
                await self.speaker.unhush()  # its answer is to be heard

    def _after_a_piece(self) -> bool:
        """Whether the model is telling something asked for, or just has."""
        answering = self._answer is not None and not self._answer.done()
        return (answering and self._telling_now) or time.monotonic() < self._more_until

    async def idle(self) -> None:
        """Wait until the answer in progress, if any, has been spoken."""
        async with self._handling:
            answer = self._answer
        if answer:
            await self._settled(answer)

    @classmethod
    async def _stop(cls, task: asyncio.Task[Any] | None) -> None:
        if task and not task.done():
            task.cancel()
        if task:
            await cls._settled(task)

    @staticmethod
    async def _settled(task: asyncio.Task[Any]) -> None:
        """Wait for ``task`` to end, whatever its outcome.

        A cancellation of the caller itself is passed on: only the task's own
        cancellation is expected here, and swallowing the caller's would lose a
        talk-over or a shutdown that arrives during the wait.
        """
        try:
            await task
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
        except Exception:
            pass

    # --- answering ------------------------------------------------------
    async def _respond(self, query: str, piece: bool = False) -> None:
        outbox = _Outbox()
        pending: PendingReply | None = None
        producer: asyncio.Task[None] | None = None
        mute: asyncio.Task[None] | None = None
        spoken: list[str] = []
        completed = False
        failed = ""
        stopped = False
        #: Set when xiaobrain is about to speak: the silencing has to end.
        ours = asyncio.Event()
        began = time.monotonic()
        try:
            pending = self.brain.begin(query)
            producer = asyncio.create_task(self._produce(pending, outbox))
            if self.settings.mute_native:
                mute = asyncio.create_task(self._mute_native(ours))
            while (text := await self._next(outbox, first=not spoken)) is not None:
                if mute:
                    # From here on the voice is ours: stop silencing the speaker.
                    await self._quiet(mute, ours)
                    mute = None
                spoken.append(text)
                at = time.monotonic()
                log.info("Speaking, %.1f s after hearing", at - began)
                try:
                    said = await self.speaker.say(text)
                except asyncio.CancelledError:
                    # Talked over: only the first part of this was heard.
                    spoken[-1] = said_by_then(text, time.monotonic() - at)
                    raise
                except Exception:
                    spoken.pop()  # the speaker never said it
                    raise
                if said is False:
                    spoken.pop()  # nothing in it for a voice: a link, marks
            if not spoken:
                # The stream ended without a word, for instance when thinking
                # used up the whole output budget. Silence is not an answer.
                written = "".join(pending.produced).strip()
                if written:
                    raise LLMError(
                        f"the reply had nothing in it a voice can say: {written[:80]!r}"
                    )
                raise LLMError("the model returned no text")
            completed = True
            self.answered += 1
        except LLMRefused as error:
            failed = "refused"
            log.warning("%s", error)
            await self._quiet(mute, ours)
            await self._apologise(query, refused=True)
        except LLMError as error:
            failed = "failed"
            self.last_error = str(error)
            log.error("No answer from the model: %s", error)
            await self._quiet(mute, ours)
            await self._apologise(query, refused=False)
        except asyncio.CancelledError:
            stopped = self._cut_for_speaker
            raise
        except SpeakerError as error:
            self.last_error = str(error)
            log.error("Could not answer %r: %s", query, error)
        except Exception as error:  # nothing here may end the listening loop
            self.last_error = str(error)
            log.exception("Could not answer %r", query)
        finally:
            # "Another one" follows only what the model really told: not an
            # apology, and not an answer nobody heard a word of.
            told = piece and not failed and (completed or bool(spoken))
            self._more_until = time.monotonic() + FOLLOW_UP_SECONDS if told else 0.0
            # Shielded so a second cancellation cannot skip the log entry.
            heard = None if completed else "".join(spoken)
            closing = asyncio.ensure_future(
                self._finish(pending, producer, mute, heard, failed, stopped)
            )
            self._closing.add(closing)
            closing.add_done_callback(self._closing.discard)
            await asyncio.shield(closing)
        if self.settings.continuous:
            try:
                await self.speaker.wake()
            except Exception as error:
                log.warning("Could not re-open the microphone: %s", error)
        await self.speaker.hush()

    async def _next(self, outbox: _Outbox, first: bool) -> str | None:
        """The next text to speak. The first words have a deadline."""
        if not first:
            return await outbox.take()
        limit = self.settings.reply_timeout
        try:
            await asyncio.wait_for(outbox.ready(), limit)
        except TimeoutError:
            # The built-in answer was already cut off; do not leave the person
            # in silence while a provider retries or stalls.
            raise LLMError(
                f"the model did not start answering within {limit:g} s"
            ) from None
        await outbox.gather(GATHER_SECONDS)
        return await outbox.take()

    async def _finish(
        self,
        pending: PendingReply | None,
        producer: asyncio.Task[None] | None,
        mute: asyncio.Task[None] | None,
        heard: str | None,
        failed: str,
        stopped: bool = False,
    ) -> None:
        for task in (mute, producer):
            if task and not task.done():
                task.cancel()
        for task in (mute, producer):
            if task:
                with suppress(asyncio.CancelledError, Exception):
                    await task
        if pending:
            try:
                pending.commit(heard, failed)
                if stopped and not (heard or "").strip():
                    # Stopped by a word to the speaker ("停", "打开灯") before
                    # anything was said: the question is not asked again
                    # together with whatever is asked next.
                    pending.set_aside()
            except Exception:
                log.exception("Could not log the answer")

    async def _produce(self, pending: PendingReply, outbox: _Outbox) -> None:
        try:
            async for piece in pending.pieces():
                outbox.put(piece)
        except asyncio.CancelledError:
            raise
        except LLMError as error:
            outbox.finish(error)
        except Exception as error:
            # Anything else a backend throws (a proxy answering with a web page,
            # credentials that stopped loading) is still "no answer".
            log.exception("The model backend failed unexpectedly")
            outbox.finish(LLMError(f"unexpected failure: {error!r}"))
        else:
            outbox.finish()

    async def _mute_native(self, ours: asyncio.Event) -> None:
        """Keep the built-in assistant quiet until the model's first words are ready.

        At least one attempt is always made, however fast the model is.
        """
        deadline = time.monotonic() + MUTE_SECONDS
        while True:
            try:
                await self.speaker.interrupt()
            except Exception as error:
                log.debug("Could not silence the speaker: %s", error)
            if time.monotonic() >= deadline:
                return
            with suppress(TimeoutError):
                await asyncio.wait_for(ours.wait(), 0.5)
            if ours.is_set():
                return  # without one more attempt: our own voice comes next

    async def _quiet(
        self, mute: asyncio.Task[None] | None, ours: asyncio.Event
    ) -> None:
        """End the silencing before xiaobrain speaks.

        An attempt that is under way is left to finish, for a moment: cut off
        half-way it would not have paused the built-in answer, and left running
        it would pause our own voice.
        """
        ours.set()
        if mute is None:
            return
        with suppress(TimeoutError):
            await asyncio.wait_for(asyncio.shield(mute), 2.0)
        await self._stop(mute)

    async def _apologise(self, query: str, refused: bool) -> None:
        name = self.settings.assistant_name
        if _CJK.search(query):
            text = (
                "这个问题我没办法回答。"
                if refused
                else f"抱歉，我现在联系不上{name}，请稍后再试。"
            )
        else:
            text = (
                "Sorry, I can't help with that one."
                if refused
                else f"Sorry, I can't reach {name} right now. Please try again later."
            )
        with suppress(Exception):
            await self.speaker.say(text)

    @property
    def last_error(self) -> str:
        """The latest problem. It stays after things work again, with its time:
        it is the only record of why the household heard an apology."""
        return self._last_error

    @last_error.setter
    def last_error(self, message: str) -> None:
        self._last_error = message
        self.last_error_at_ms = int(time.time() * 1000) if message else 0

    def status(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "started_ms": self.started_ms,
            "answered": self.answered,
            "last_error": self.last_error,
            "last_error_at_ms": self.last_error_at_ms,
        }
