"""`xiaobrain check`: try every part against the real speaker and model, one by one.

The service rests on a handful of things only a real speaker can confirm: that
the cloud call makes it talk, that it reports when it is talking, that a pause
silences the built-in assistant, that what people say shows up in the account's
history within a second or two, and that the microphone can be re-opened. This walks through them and says plainly which hold.
"""

from __future__ import annotations

import asyncio
import time
from typing import Callable

from xiaobrain.brain import CONSOLIDATE_SYSTEM, MemoryUpdate
from xiaobrain.config import Settings
from xiaobrain.llm.base import LLM, ChatMessage, SystemBlock
from xiaobrain.prompt import INSTRUCTIONS, MEMORY_OFF, render_user
from xiaobrain.speaker.base import Utterance
from xiaobrain.speaker.xiaomi import XiaomiSpeaker

TEST_SENTENCE = "你好，这是一次测试。如果你听到这句话，说明我可以通过音箱说话了。"
ASK_FOR = "小爱同学，给我讲个故事"
PLAIN_QUESTION = "小爱同学，今天星期几"
WITHOUT_WAKE_WORD = "今天星期几"
#: Seconds a person has to say it; the microphone closes sooner than that.
FOLLOW_UP_WAIT = 15.0
OK, WARN, FAIL = "ok", "check", "FAILED"


class Report:
    """Collects the outcome of each step and prints it as it goes."""

    def __init__(self, out: Callable[[str], None]) -> None:
        self.out = out
        self.failed: list[str] = []
        self.warned: list[str] = []

    def step(self, number: int, total: int, title: str) -> None:
        self.out(f"\n[{number}/{total}] {title}")

    def result(self, state: str, title: str, detail: str) -> None:
        self.out(f"      {state}: {detail}")
        if state == FAIL:
            self.failed.append(title)
        elif state == WARN:
            self.warned.append(title)

    def note(self, text: str) -> None:
        self.out(f"      {text}")


async def _status_timeline(
    speaker: XiaomiSpeaker, seconds: float, pace: float
) -> tuple[float | None, float | None]:
    """When the speaker started and stopped reporting that it is playing."""
    began = time.monotonic()
    started = stopped = None
    while time.monotonic() - began < seconds:
        playing = await speaker.is_playing()
        now = time.monotonic() - began
        if playing and started is None:
            started = now
        if started is not None and not playing:
            stopped = now
            break
        await asyncio.sleep(0.3 * pace)
    return started, stopped


async def _next_utterance(speaker: XiaomiSpeaker, seconds: float) -> Utterance | None:
    """What is said next, not counting the wake word by itself."""
    deadline = time.monotonic() + seconds
    while (left := deadline - time.monotonic()) > 0:
        try:
            heard = await asyncio.wait_for(speaker.listen(), left)
        except TimeoutError:
            return None
        if heard.text.strip("，。！？,.!? ") != speaker.settings.wake_word:
            return heard
    return None


async def run_check(
    settings: Settings,
    speaker: XiaomiSpeaker,
    llm_factory: Callable[[], LLM],
    out: Callable[[str], None] = print,
    listen_seconds: float = 60.0,
) -> bool:
    """Run every step. Returns True when nothing failed."""
    report = Report(out)
    total = 8
    pace = speaker.pace
    out("xiaobrain check: trying each part against your real speaker and model.")

    # 1. Login and speaker selection. Without this nothing else can be tried.
    title = "Xiaomi login and speaker"
    report.step(1, total, title)
    try:
        await speaker.start()
    except Exception as error:
        report.result(FAIL, title, str(error))
        out("\nResult: the speaker cannot be reached, so the other steps were skipped.")
        return False
    report.result(
        OK,
        title,
        f"using {speaker.device.get('name')!r}, model {speaker.hardware}, "
        f"mi_did {speaker.did or 'unknown'}",
    )

    # 2. Speaking, and whether the speaker reports that it is talking.
    title = "Speaking"
    report.step(2, total, title)
    try:
        if speaker._tts_by_command:
            await speaker._action(speaker._actions[0], [TEST_SENTENCE])
            how = "MIoT action"
        else:
            accepted = await speaker.mina.text_to_speech(
                speaker.device_id, TEST_SENTENCE
            )
            how = "cloud text-to-speech"
            if not accepted:
                raise RuntimeError("the speaker refused the text-to-speech request")
        window = 20.0 * max(pace, 0.02)
        started, stopped = await _status_timeline(speaker, window, pace)
        if started is None:
            report.result(
                WARN,
                title,
                f"sent by {how}, but the speaker never reported that it was "
                "talking. Did you hear the test sentence? If not, set "
                "`tts_via: command` (or `ubus`) and run the check again. If you "
                "did, answers will still be spoken, only the pauses between "
                "sentences may be off.",
            )
        elif stopped is None:
            report.result(
                WARN,
                title,
                f"sent by {how}; it reported talking after {started:.1f} s and "
                f"was still talking {window:g} s later",
            )
        else:
            report.result(
                OK,
                title,
                f"sent by {how}; it reported talking after {started:.1f} s and "
                f"finished after {stopped:.1f} s",
            )
    except Exception as error:
        report.result(FAIL, title, str(error))

    # 3. Hearing: what someone says must appear in the account's history.
    title = "Hearing"
    report.step(3, total, title)
    heard: Utterance | None = None
    listening = asyncio.create_task(speaker.listen())
    try:
        # The first poll only notes where the history stands; wait for it, so
        # that only what is said from now on counts.
        deadline = time.monotonic() + 30.0
        while not speaker.last_poll_ms:
            if listening.done() or time.monotonic() > deadline:
                raise RuntimeError(
                    "could not read the conversation history: "
                    + (speaker.last_error or "no answer from Xiaomi")
                )
            await asyncio.sleep(0.05)
        out(
            f'      Say this to the speaker now: "{ASK_FOR}" '
            f"(waiting up to {listen_seconds:g} s)"
        )
        asked = time.monotonic()
        heard = await asyncio.wait_for(listening, listen_seconds)
        waited = time.monotonic() - asked
        late = max(0.0, time.time() - heard.ts_ms / 1000)
        kinds = [a.get("type") for a in heard.raw.get("answers") or []]
        # A request like this one may be answered with a recording, which
        # the history shows as an audio entry (see `native_action`).
        did = ", read as: the speaker started to play something" * heard.native_action
        report.result(
            OK,
            title,
            f"heard {heard.text!r} after {waited:.1f} s, {late:.1f} s after "
            "Xiaomi noted it down; the built-in assistant "
            f"answered {heard.native_answer[:40]!r} (answer types: {kinds}{did})",
        )
    except TimeoutError:
        report.result(
            FAIL,
            title,
            "nothing appeared in the conversation history. Check that the "
            "speaker heard you (it should answer by itself) and that "
            f"`hardware` is right (using {speaker.hardware}).",
        )
    except Exception as error:
        report.result(FAIL, title, str(error))
    finally:
        listening.cancel()
        await asyncio.gather(listening, return_exceptions=True)

    # 4. Silencing the built-in assistant while it answers.
    title = "Silencing the built-in answer"
    report.step(4, total, title)
    try:
        if heard is None:
            report.result(WARN, title, "skipped, because nothing was heard")
        elif not await speaker.is_playing():
            report.result(
                WARN,
                title,
                "the built-in answer had already ended, so the pause could not "
                "be tried. Run the check again with a question that has a long "
                "answer.",
            )
        else:
            await speaker.mina.player_pause(speaker.device_id)
            await asyncio.sleep(1.0 * pace)
            if await speaker.is_playing():
                report.result(
                    FAIL,
                    title,
                    "the speaker kept talking after the pause command. The "
                    "model's answer would talk over the built-in one.",
                )
            else:
                report.result(OK, title, "it stopped talking when paused")
    except Exception as error:
        report.result(FAIL, title, str(error))

    # 5. Re-opening the microphone, which lets follow-ups skip the wake word.
    # Only a person speaking into it shows that it is open.
    title = "Re-opening the microphone"
    report.step(5, total, title)
    plain: Utterance | None = None
    problem = ""
    ways = [speaker.wake_way]
    ways.append("command" if ways[0] == "action" else "action")
    if heard is None:
        report.result(WARN, title, "skipped, because nothing was heard")
        ways = []
    for way in ways:
        try:
            await asyncio.sleep(3.0 * pace)
            await speaker.wake(way)
        except Exception as error:
            problem = str(error)
            report.note(f"{way}: {error}")
            continue
        out(
            f'      Say this now, WITHOUT the wake word: "{WITHOUT_WAKE_WORD}" '
            f"(waiting {FOLLOW_UP_WAIT:g} s; tried by {way})"
        )
        plain = await _next_utterance(speaker, FOLLOW_UP_WAIT * max(pace, 0.05))
        if plain is not None:
            break
    if plain is not None:
        advice = "" if way == ways[0] else f" Set `wake_via: {way}` to use it."
        report.result(
            OK if way == ways[0] else WARN,
            title,
            f"it listened without the wake word (by {way}): heard "
            f"{plain.text!r}.{advice}",
        )
    elif ways:
        report.result(
            WARN,
            title,
            f"nothing was heard without the wake word{f' ({problem})' * bool(problem)}. "
            "Follow-up questions will need the wake word; set `continuous: false` "
            "to stop trying.",
        )

    # 6. How the history records a plain question. What it shows the speaker
    # playing is left to the speaker (`native_actions`); a question must not
    # look like that.
    title = "A plain question in the history"
    report.step(6, total, title)
    try:
        if heard is None:
            report.result(WARN, title, "skipped, because nothing was heard")
        else:
            if plain is None:
                out(
                    f'      Say this to the speaker now: "{PLAIN_QUESTION}" '
                    f"(waiting up to {listen_seconds:g} s)"
                )
                plain = await _next_utterance(speaker, listen_seconds)
            if plain is None:
                report.result(WARN, title, "nothing was heard this time; not tried")
            else:
                kinds = [a.get("type") for a in plain.raw.get("answers") or []]
                if plain.native_action:
                    report.result(
                        WARN,
                        title,
                        f"heard {plain.text!r}; its record has an audio entry "
                        f"(answer types: {kinds}), which is how the history "
                        "shows something being played. On this speaker set "
                        "`native_actions: false`, or questions like this one "
                        "would be left to the built-in assistant.",
                    )
                else:
                    report.result(
                        OK,
                        title,
                        f"heard {plain.text!r}, recorded as a spoken answer "
                        f"(answer types: {kinds})",
                    )
    except Exception as error:
        report.result(WARN, title, f"could not be tried: {error}")

    # 7 and 8. The model: a spoken reply, then a memory extraction.
    title = "Model reply"
    report.step(7, total, title)
    llm: LLM | None = None
    try:
        llm = llm_factory()
        system = [
            SystemBlock(
                INSTRUCTIONS.format(name=settings.assistant_name) + "\n\n" + MEMORY_OFF
            )
        ]
        question = render_user("用一句话跟我打个招呼", int(time.time() * 1000), None)
        began = time.monotonic()
        first = None
        text = ""
        async for delta in llm.stream(system, [ChatMessage("user", question)]):
            if first is None:
                first = time.monotonic() - began
            text += delta
        report.result(
            OK,
            title,
            f"{llm.last_usage.get('served_by') or llm.model} said {text.strip()!r}; "
            f"first words after {first:.1f} s, done after "
            f"{time.monotonic() - began:.1f} s",
        )
    except Exception as error:
        report.result(FAIL, title, str(error))
        replied = False
    else:
        replied = True

    title = "Memory extraction"
    report.step(8, total, title)
    try:
        if llm is None or not replied:
            # The same cause would fail again; one report of it is enough.
            report.result(WARN, title, "skipped, because the model did not answer")
        else:
            update = await llm.extract(
                CONSOLIDATE_SYSTEM,
                "<existing_memory>\n(empty)\n</existing_memory>\n\n<conversation>\n"
                "Person: [2026-01-02 09:00 Friday] 记住我对花生过敏\n"
                f"{settings.assistant_name}: 好的，我记住了。\n</conversation>",
                MemoryUpdate,
            )
            report.result(OK, title, f"it would remember: {update.add}")
    except Exception as error:
        report.result(FAIL, title, str(error))
    finally:
        if llm is not None:
            await llm.close()

    if report.failed:
        out(
            f"\nResult: {len(report.failed)} part(s) failed: {', '.join(report.failed)}."
        )
    elif report.warned:
        out(
            f"\nResult: nothing failed; look at the notes for: "
            f"{', '.join(report.warned)}."
        )
    else:
        out("\nResult: everything works. Start the service with: xiaobrain run")
    return not report.failed
