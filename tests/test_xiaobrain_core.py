"""Offline tests for xiaobrain's settings, storage, prompt, brain and engine."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from fakes.pdf import tiny_pdf

from xiaobrain.brain import Brain, MemoryEdit, MemoryUpdate
from xiaobrain.config import Settings
from xiaobrain.documents import NotADocument, document_text
from xiaobrain.engine import ROUTE_IGNORE, ROUTE_MODEL, ROUTE_NATIVE, Engine
from xiaobrain.llm.base import LLM, LLMError, LLMRefused
from xiaobrain.prompt import build_messages, build_system
from xiaobrain.speaker.base import Speaker, Utterance
from xiaobrain.store import DocumentTooLarge, Store, now_ms
from xiaobrain.text import estimate_tokens, for_speech, speech_chunks, speech_seconds


class FakeLLM(LLM):
    """Scripted model: records every request and replies from a queue."""

    provider = "fake"
    model = "fake-model"

    def __init__(self) -> None:
        self.last_usage = {}
        self.requests: list[tuple[list, list]] = []
        self.replies: list = []
        self.extractions: list[tuple[str, str]] = []
        self.update = MemoryUpdate(summary="", add=[], update=[], remove=[])
        self.delay = 0.0

    async def stream(self, system, messages):
        self.requests.append((system, messages))
        reply = self.replies.pop(0) if self.replies else "好的。"
        if isinstance(reply, Exception):
            raise reply
        for index in range(0, len(reply), 4):
            if self.delay:
                await asyncio.sleep(self.delay)
            yield reply[index : index + 4]

    async def extract(self, system, prompt, schema):
        self.extractions.append((system, prompt))
        if isinstance(self.update, Exception):
            raise self.update
        return self.update

    async def close(self) -> None:
        pass


class FakeSpeaker(Speaker):
    def __init__(self) -> None:
        self.queue: asyncio.Queue[Utterance] = asyncio.Queue()
        self.events: list[tuple[str, str]] = []
        self.say_seconds = 0.0
        self.fail_start = 0

    def hear(self, text: str) -> None:
        self.queue.put_nowait(Utterance(text, now_ms(), "小爱的回答"))

    @property
    def said(self) -> list[str]:
        return [detail for kind, detail in self.events if kind == "say"]

    async def start(self) -> None:
        if self.fail_start:
            self.fail_start -= 1
            raise RuntimeError("login failed")
        self.events.append(("start", ""))

    async def listen(self) -> Utterance:
        return await self.queue.get()

    async def say(self, text: str) -> None:
        self.events.append(("say", text))
        await asyncio.sleep(self.say_seconds)

    async def interrupt(self) -> None:
        self.events.append(("interrupt", ""))

    async def wake(self) -> None:
        self.events.append(("wake", ""))

    async def close(self) -> None:
        pass


class Base(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def make(self, **options):
        settings = Settings(data_dir=self.tmp.name, timezone="UTC", **options)
        store = Store(
            settings.db_path,
            settings.data_path / "transcripts",
            settings.data_path / "memory.md",
        )
        self.addCleanup(store.close)
        llm = FakeLLM()
        return settings, store, llm, Brain(settings, store, llm)


class SettingsTests(unittest.TestCase):
    def test_defaults_and_validation(self):
        settings = Settings()
        self.assertEqual(
            (
                settings.provider,
                settings.model,
                settings.effort,
                settings.assistant_name,
            ),
            ("claude", "claude-opus-5-6", "low", "Claude"),
        )
        self.assertTrue(settings.token_path.endswith("mi.token"))
        with self.assertRaises(ValueError):
            Settings(provider="gemini")
        openai = Settings(provider="openai")
        self.assertEqual(
            (openai.model, openai.effort, openai.assistant_name),
            ("gpt-6.3-astra", "", "ChatGPT"),
        )
        with self.assertRaises(ValueError):
            Settings(mode="keyword", keywords=[])

    def test_precedence_file_env_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.yaml"
            path.write_text(
                "hardware: LX06\naccount: ''\nmodel: from-file\ncontinuous: false\n"
                "keywords: [嘿]\nmax_tokens: 100\n"
            )
            env = {
                "MI_USER": "env-user",
                "XIAOBRAIN_MODEL": "from-env",
                "XIAOBRAIN_CONTINUOUS": "true",
                "XIAOBRAIN_SESSION_IDLE_MINUTES": "2.5",
                "XIAOBRAIN_KEYWORDS": "请, 帮我",
            }
            settings = Settings.load(path, {"max_tokens": 7, "provider": None}, env)
            # An empty value in the file does not hide the environment.
            self.assertEqual(settings.account, "env-user")
            self.assertEqual(settings.model, "from-env")
            self.assertIs(settings.continuous, True)
            self.assertEqual(settings.session_idle_minutes, 2.5)
            self.assertEqual(settings.keywords, ["请", "帮我"])
            self.assertEqual(settings.max_tokens, 7)
            self.assertEqual(settings.hardware, "LX06")
            # YAML reads unquoted digits and `off` as a number and a boolean.
            path.write_text("mi_did: 123456789\nsession_idle_minutes: 3\n")
            typed = Settings.load(path, env={})
            self.assertEqual(
                (typed.mi_did, typed.session_idle_minutes), ("123456789", 3.0)
            )
            for bad in (
                "admin_token: off\n",
                "continuous: 'yes'\n",
                "max_tokens: many\n",
            ):
                path.write_text(bad)
                with self.assertRaisesRegex(ValueError, "wrong type"):
                    Settings.load(path, env={})
            path.write_text("no_such_setting: 1\n")
            with self.assertRaises(ValueError):
                Settings.load(path, env={})
            with self.assertRaises(ValueError):
                Settings.load(None, env={"XIAOBRAIN_CONTINUOUS": "maybe"})


class TextTests(unittest.IsolatedAsyncioTestCase):
    async def chunks(self, deltas):
        async def gen():
            for delta in deltas:
                yield delta

        return [piece async for piece in speech_chunks(gen())]

    async def test_speech_chunks(self):
        self.assertEqual(
            await self.chunks(["你好", "。今天", "天气", "不错！", "再见"]),
            ["你好。", "今天天气不错！", "再见"],
        )
        # A decimal point is not the end of a sentence; ". " is.
        self.assertEqual(
            await self.chunks(["Pi is 3", ".14. ", "Yes"]), ["Pi is 3.14.", " Yes"]
        )
        long_clause = "这是一个很长很长的句子" * 6 + "，后面还有"
        pieces = await self.chunks([long_clause])
        self.assertEqual("".join(pieces), long_clause)
        self.assertTrue(pieces[0].endswith("，"))
        self.assertEqual(await self.chunks(["  ", "\n"]), [])

    def test_cleaning_and_estimates(self):
        self.assertEqual(
            for_speech("**你好**，看 [这里](https://x.y/z)\n- 第一\n- 第二 `code`"),
            "你好，看 这里，第一，第二 code",
        )
        self.assertEqual(for_speech("see https://example.com now"), "see now")
        self.assertAlmostEqual(speech_seconds("你好世界你好世界一"), 2.0)
        self.assertEqual(estimate_tokens("你好"), 2)
        self.assertEqual(estimate_tokens("abcdefgh"), 2)


class DocumentTests(unittest.TestCase):
    def test_text_and_pdf_uploads(self):
        self.assertEqual(
            document_text("\ufeff晚上十点睡觉".encode("utf-8")), "晚上十点睡觉"
        )
        self.assertEqual(
            document_text(tiny_pdf("Bins go out on Tuesday")), "Bins go out on Tuesday"
        )
        cases = {
            "gbk": ("周五吃饺子".encode("gbk"), "Only UTF-8 text and PDF"),
            "utf-16": ("hello".encode("utf-16"), "Only UTF-8 text and PDF"),
            "scan": (tiny_pdf(), "no text in it"),
            "broken": (b"%PDF-1.7\n1 0 obj", "could not be read"),
        }
        for label, (data, message) in cases.items():
            with self.subTest(label):
                with self.assertRaisesRegex(NotADocument, message):
                    document_text(data)


class StoreTests(Base):
    async def test_sessions_documents_and_transcript(self):
        settings, store, _, _ = self.make()
        first = store.open_session(1_000, idle_ms=60_000)
        store.add_turn(first, "user", "hi", 1_000, label="Person")
        self.assertEqual(store.open_session(30_000, 60_000), first)
        self.assertNotEqual(store.open_session(200_000, 60_000), first)
        self.assertEqual([s.id for s in store.sessions_to_consolidate(10**15)], [1, 2])

        doc = store.put_document("家规.md", "晚上十点睡觉", 100)
        self.assertEqual(store.put_document("家规.md", "晚上九点睡觉", 100).id, doc.id)
        with self.assertRaises(DocumentTooLarge):
            store.put_document("big", "字" * 200, 100)
        self.assertEqual([d.text for d in store.documents()], ["晚上九点睡觉"])
        self.assertTrue(store.remove_document("家规.md"))

        files = list((settings.data_path / "transcripts").glob("*.md"))
        self.assertEqual(len(files), 1)
        self.assertIn("**Person**: hi", files[0].read_text())

    async def test_data_survives_reopen(self):
        settings, store, _, _ = self.make()
        store.add_memory("女儿叫小满", "manual")
        store.close()
        reopened = Store(settings.db_path)
        self.addCleanup(reopened.close)
        self.assertEqual([m.text for m in reopened.memories()], ["女儿叫小满"])


class BrainTests(Base):
    async def test_context_memory_and_history_reach_the_model(self):
        settings, store, llm, brain = self.make(persona="家里有一只叫年糕的猫")
        store.put_document("wifi.txt", "Wi-Fi 密码是 tangyuan2024", 1000)
        store.add_memory("主人叫一天", "manual")
        llm.replies = ["你好。我是 Claude。", "密码是 tangyuan2024。"]
        self.assertEqual(await brain.ask("你好"), "你好。我是 Claude。")
        await brain.ask("Wi-Fi 密码是多少")

        system, messages = llm.requests[1]
        self.assertEqual([block.cache for block in system], [True, True])
        self.assertIn("年糕", system[0].text)
        self.assertIn('<document name="wifi.txt">', system[0].text)
        self.assertIn("tangyuan2024", system[0].text)
        self.assertIn("- 主人叫一天", system[1].text)
        self.assertEqual([m.role for m in messages], ["user", "assistant", "user"])
        self.assertRegex(messages[0].text, r"^\[\d{4}-\d\d-\d\d \d\d:\d\d \w+\] 你好$")
        self.assertEqual(messages[1].text, "你好。我是 Claude。")
        # The stable part of the prompt is identical between requests.
        self.assertEqual(llm.requests[0][0], system)
        self.assertEqual(llm.requests[0][1][0], messages[0])

    async def test_partial_answer_is_logged_when_the_model_fails(self):
        _, store, llm, brain = self.make()

        async def broken(system, messages):
            yield "第一句。"
            raise LLMError("boom")

        llm.stream = broken
        with self.assertRaises(LLMError):
            await brain.ask("讲个故事")
        turns = store.recent_turns()
        self.assertEqual([t.text for t in turns], ["讲个故事", "第一句。"])
        self.assertTrue(turns[1].meta["interrupted"])

    async def test_consolidation_updates_memory_and_feeds_next_session(self):
        settings, store, llm, brain = self.make(session_idle_minutes=1)
        old = store.add_memory("主人喜欢喝咖啡", "manual")
        gone = store.add_memory("主人住在上海", "manual")
        await brain.ask("记住我下周五要去看牙医，另外我现在改喝茶了")
        self.assertEqual(await brain.consolidate_due(), 0)  # still active

        llm.update = MemoryUpdate(
            summary="主人说了看牙医的安排和改喝茶。",
            add=["主人 2026 年 1 月 2 日要去看牙医", "主人喜欢喝茶"],
            update=[MemoryEdit(id=old, text="主人以前喜欢喝咖啡，现在改喝茶了")],
            remove=[gone, 999],
        )
        self.assertEqual(await brain.consolidate_due(force=True), 1)
        system, prompt = llm.extractions[0]
        self.assertIn(f"[{old}] 主人喜欢喝咖啡", prompt)
        self.assertIn("Person: [", prompt)
        self.assertIn("记住我下周五要去看牙医", prompt)
        texts = [m.text for m in store.memories()]
        self.assertEqual(
            texts,
            [
                "主人以前喜欢喝咖啡，现在改喝茶了",
                "主人 2026 年 1 月 2 日要去看牙医",
                "主人喜欢喝茶",
            ],
        )
        self.assertIn("看牙医", (settings.data_path / "memory.md").read_text())

        # A later conversation is a new session that starts from memory.
        await brain.ask("我周五有什么安排")
        system, messages = llm.requests[-1]
        self.assertIn("看牙医", system[1].text)
        self.assertIn("<recent_conversations>", system[1].text)
        self.assertIn("主人说了看牙医的安排", system[1].text)
        self.assertEqual(len(messages), 1)
        self.assertEqual(len({t.session_id for t in store.recent_turns()}), 2)

    async def test_distilling_waits_for_the_answer_and_never_runs_twice(self):
        settings, store, llm, brain = self.make()
        pending = brain.begin("记住我喜欢喝茶")
        # "Distill now" while the answer is still being spoken leaves it alone.
        self.assertEqual(await brain.consolidate_due(force=True), 0)
        async for _ in pending.pieces():
            pass
        pending.commit()
        llm.update = MemoryUpdate(
            summary="s", add=["主人喜欢喝茶"], update=[], remove=[]
        )
        done = await asyncio.gather(
            brain.consolidate_due(force=True), brain.consolidate_due(force=True)
        )
        self.assertEqual(sorted(done), [0, 1])
        self.assertEqual([m.text for m in store.memories()], ["主人喜欢喝茶"])
        self.assertEqual(len(store.session_turns(1)), 2)
        # The readable copy follows manual edits too.
        store.add_memory("奶奶对花生过敏", "manual")
        self.assertIn("花生", (settings.data_path / "memory.md").read_text())
        store.remove_memory(2)
        self.assertNotIn("花生", (settings.data_path / "memory.md").read_text())

    async def test_failed_consolidation_is_retried_then_parked(self):
        _, store, llm, brain = self.make()
        await brain.ask("hello")
        llm.update = LLMError("down")
        for _ in range(4):
            self.assertEqual(await brain.consolidate_due(force=False), 0)
        store.db.execute("UPDATE sessions SET last_ms = 0")
        for _ in range(5):
            await brain.consolidate_due()
        self.assertEqual(len(llm.extractions), 3)
        self.assertFalse(store.get_session(1).consolidated)
        llm.update = MemoryUpdate(summary="s", add=[], update=[], remove=[])
        self.assertEqual(await brain.consolidate_due(force=True), 1)


class EngineTests(Base):
    def engine(self, **options):
        settings, store, llm, brain = self.make(**options)
        speaker = FakeSpeaker()
        engine = Engine(settings, store, brain, speaker)
        return engine, speaker, llm, store

    async def run_engine(self, engine):
        task = asyncio.create_task(engine.run())

        async def stop():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        self.addAsyncCleanup(stop)
        return task

    async def settle(self, engine, speaker):
        while not speaker.queue.empty():
            await asyncio.sleep(0)
        await asyncio.sleep(0.01)
        await engine.idle()

    def test_routing(self):
        engine, _, _, _ = self.engine()
        cases = {
            "小爱同学": ROUTE_IGNORE,
            "": ROUTE_IGNORE,
            "打开客厅的灯": ROUTE_NATIVE,
            "播放周杰伦的歌": ROUTE_NATIVE,
            "今天天气怎么样": ROUTE_NATIVE,
            "帮我定一个七点的闹钟": ROUTE_NATIVE,
            "turn off the lights": ROUTE_NATIVE,
            "给我讲个笑话": ROUTE_MODEL,
            "请问量子计算是什么": ROUTE_MODEL,
            "what is the capital of France": ROUTE_MODEL,
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(engine.route(text)[0], expected)
        self.assertEqual(engine.route("小爱同学，你觉得呢"), (ROUTE_MODEL, "你觉得呢"))
        keyword, _, _, _ = self.engine(mode="keyword", keywords=["请问", "请"])
        self.assertEqual(
            keyword.route("请问一加一等于几"), (ROUTE_MODEL, "一加一等于几")
        )
        self.assertEqual(keyword.route("给我讲个笑话")[0], ROUTE_NATIVE)
        self.assertEqual(keyword.route("请")[0], ROUTE_IGNORE)

    async def test_answer_is_spoken_logged_and_followed_by_wake(self):
        engine, speaker, llm, store = self.engine()
        llm.replies = ["第一句。第二句！"]
        await self.run_engine(engine)
        speaker.hear("给我讲个笑话")
        await self.settle(engine, speaker)
        kinds = [kind for kind, _ in speaker.events]
        self.assertEqual(kinds[0], "start")
        self.assertIn("interrupt", kinds)  # the built-in answer is cut off first
        self.assertLess(kinds.index("interrupt"), kinds.index("say"))
        self.assertEqual("".join(speaker.said), "第一句。第二句！")
        self.assertEqual(kinds[-1], "wake")
        self.assertEqual(
            [(t.role, t.text) for t in store.recent_turns()],
            [("user", "给我讲个笑话"), ("assistant", "第一句。第二句！")],
        )
        self.assertFalse(store.recent_turns()[1].meta["interrupted"])
        self.assertEqual(store.recent_utterances()[0]["route"], ROUTE_MODEL)
        self.assertEqual(store.recent_utterances()[0]["native_answer"], "小爱的回答")
        self.assertEqual(engine.status()["answered"], 1)

    async def test_native_commands_and_own_wake_word_are_left_alone(self):
        engine, speaker, llm, store = self.engine()
        await self.run_engine(engine)
        speaker.hear("打开客厅的灯")
        speaker.hear("小爱同学")
        await self.settle(engine, speaker)
        self.assertEqual(llm.requests, [])
        self.assertEqual(speaker.said, [])
        self.assertEqual(
            [u["route"] for u in store.recent_utterances()],
            [ROUTE_NATIVE, ROUTE_IGNORE],
        )
        self.assertEqual(store.recent_turns(), [])

    async def test_talking_over_an_answer_stops_it_and_logs_what_was_heard(self):
        engine, speaker, llm, store = self.engine(continuous=False)
        llm.replies = ["一。" + "二二二二二二二二二二。" * 30, "好的，换个话题。"]
        speaker.say_seconds = 0.05
        await self.run_engine(engine)
        speaker.hear("讲个很长的故事")
        await asyncio.sleep(0.08)
        speaker.hear("换个话题")
        await self.settle(engine, speaker)

        turns = store.recent_turns()
        self.assertEqual(
            [t.role for t in turns], ["user", "assistant", "user", "assistant"]
        )
        self.assertTrue(turns[1].meta["interrupted"])
        self.assertLess(len(turns[1].text), len("一。" + "二二二二二二二二二二。" * 30))
        self.assertTrue("".join(speaker.said).startswith(turns[1].text))
        self.assertEqual(turns[3].text, "好的，换个话题。")
        # The model is told the earlier answer was cut off.
        self.assertTrue(llm.requests[1][1][1].text.endswith("[interrupted]"))
        self.assertNotIn(("wake", ""), speaker.events)

    async def test_native_command_also_stops_an_answer(self):
        engine, speaker, llm, store = self.engine()
        llm.replies = ["很长。" * 200]
        speaker.say_seconds = 0.05
        await self.run_engine(engine)
        speaker.hear("讲个故事")
        await asyncio.sleep(0.08)
        speaker.hear("暂停")
        await self.settle(engine, speaker)
        said = len(speaker.said)
        await asyncio.sleep(0.15)
        self.assertEqual(len(speaker.said), said)
        self.assertTrue(store.recent_turns()[-1].meta["interrupted"])

    async def test_model_failures_are_spoken_and_do_not_stop_the_loop(self):
        engine, speaker, llm, store = self.engine()
        llm.replies = [LLMError("no network"), LLMRefused("declined"), "现在好了。"]
        await self.run_engine(engine)
        speaker.hear("你好吗")
        await self.settle(engine, speaker)
        speaker.hear("how are you")
        await self.settle(engine, speaker)
        speaker.hear("再试一次")
        await self.settle(engine, speaker)
        self.assertEqual(
            speaker.said,
            [
                "抱歉，我现在联系不上Claude，请稍后再试。",
                "Sorry, I can't help with that one.",
                "现在好了。",
            ],
        )
        self.assertEqual(engine.status()["last_error"], "no network")

    async def test_speaker_connection_is_retried(self):
        engine, speaker, llm, _ = self.engine()
        speaker.fail_start = 1
        original = asyncio.sleep
        delays = []

        async def fast_sleep(delay, *args):
            delays.append(delay)
            await original(0)

        asyncio.sleep = fast_sleep
        self.addCleanup(setattr, asyncio, "sleep", original)
        await self.run_engine(engine)
        for _ in range(20):
            await original(0)
        self.assertIn(30.0, delays)
        self.assertEqual(engine.status()["state"], "listening")


if __name__ == "__main__":
    unittest.main()
