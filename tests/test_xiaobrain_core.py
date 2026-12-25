"""Offline tests for xiaobrain's settings, storage, prompt, brain and engine."""

from __future__ import annotations

import asyncio
import json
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
        self.saying = ""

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
        self.saying = text
        try:
            await asyncio.sleep(self.say_seconds)
        finally:
            self.saying = ""

    async def interrupt(self) -> None:
        self.events.append(("interrupt", ""))
        if self.saying:
            # A pause cuts off whatever is playing, our own voice included.
            self.events.append(("cut", self.saying))
            self.saying = ""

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

    def test_environment_values(self):
        def load(**env):
            return Settings.load(None, env=env)

        # Regular expressions contain commas, so a list is a JSON array or one
        # item per line; only keywords may be a comma-separated line.
        patterns = [r"(音量|声音).{0,4}(大|小)", r"^(开灯,关灯)$"]
        for raw in (json.dumps(patterns), "\n".join(patterns)):
            self.assertEqual(
                load(XIAOBRAIN_NATIVE_PATTERNS=raw).native_patterns, patterns
            )
        self.assertEqual(
            load(XIAOBRAIN_NATIVE_PATTERNS=patterns[0]).native_patterns, patterns[:1]
        )
        self.assertEqual(load(XIAOBRAIN_KEYWORDS='["嘿", "请"]').keywords, ["嘿", "请"])
        # An empty variable means "not set", as an empty key in a file does.
        blank = load(
            XIAOBRAIN_CONTINUOUS="",
            XIAOBRAIN_KEYWORDS="",
            XIAOBRAIN_MODEL="",
            XIAOBRAIN_MAX_TOKENS="",
            MI_USER="",
        )
        self.assertEqual(
            (blank.continuous, blank.keywords, blank.model, blank.max_tokens),
            (True, ["请问", "请", "帮我"], "claude-opus-5-6", 8000),
        )
        problems = {
            "XIAOBRAIN_MAX_TOKENS": ("many", "XIAOBRAIN_MAX_TOKENS: expected a number"),
            "XIAOBRAIN_NATIVE_PATTERNS": ('["a", 1]', "JSON array of strings"),
            "XIAOBRAIN_KEYWORDS": ("[oops", "not a valid JSON array"),
        }
        for name, (value, message) in problems.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                load(**{name: value})

    def test_mistakes_are_named_at_start(self):
        mistakes = {
            "timezone": ({"timezone": "Asia/Beijing"}, "not an IANA zone name"),
            "regex": (
                {"native_patterns": ["^(开灯"]},
                "native_patterns: .* not a valid",
            ),
            "port": ({"admin_port": 70000}, "admin_port must be 0 to 65535"),
            "timeout": ({"reply_timeout": 0}, "must be positive"),
            # A key from a settings file outranks the SDK's own variable, so a
            # provider switched on the command line must not get the other's key.
            "claude key to openai": (
                {"provider": "openai", "api_key": "sk-ant-abc"},
                "looks like a key for claude",
            ),
            "openai key to claude": (
                {"provider": "claude", "api_key": "sk-proj-abc"},
                "looks like a key for openai",
            ),
        }
        for label, (options, message) in mistakes.items():
            with self.subTest(label), self.assertRaisesRegex(ValueError, message):
                Settings(**options)
        self.assertEqual(Settings(timezone="Europe/London").timezone, "Europe/London")
        self.assertEqual(Settings(api_key="sk-ant-abc").api_key, "sk-ant-abc")
        self.assertEqual(Settings(api_key="test").api_key, "test")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.yaml"
            path.write_text("provider: [claude\n")
            with self.assertRaisesRegex(ValueError, "cannot be read as settings"):
                Settings.load(path, env={})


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
        # A long clause is not cut inside a number.
        number = "x" * 58 + " 1,000 and more"
        self.assertEqual(await self.chunks([number]), [number])

    def test_cleaning_and_estimates(self):
        self.assertEqual(
            for_speech("**你好**，看 [这里](https://x.y/z)\n- 第一\n- 第二 `code`"),
            "你好，看 这里，第一，第二 code",
        )
        self.assertEqual(for_speech("see https://example.com now"), "see now")
        spoken = {
            # Symbols between numbers are read out, never dropped.
            "水开后再煮8~10分钟": "水开后再煮8到10分钟",
            "成人每次吃1~2片": "成人每次吃1到2片",
            "3*4等于12": "3乘以4等于12",
            "It takes 8~10 minutes, *really*.": "It takes 8 to 10 minutes, really.",
            # Text after a link survives, and so do names with marks in them.
            "官网是https://www.mi.com，上面有说明书。": "官网是，上面有说明书。",
            "C# 和 snake_case 都保留": "C# 和 snake_case 都保留",
            "# 标题\n> 引用\n1. 第一步\n2. 第二步": "标题，引用，第一步，第二步",
        }
        for written, heard in spoken.items():
            with self.subTest(written):
                self.assertEqual(for_speech(written), heard)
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

    async def test_usage_is_logged_with_the_reply_it_belongs_to(self):
        _, store, llm, brain = self.make()
        original = llm.stream

        async def stream(system, messages):
            async for piece in original(system, messages):
                yield piece
            llm.last_usage = {"output_tokens": len(llm.requests)}

        llm.stream = stream
        pending = brain.begin("第一个问题")
        async for _ in pending.pieces():
            pass
        # Memory distillation uses the same backend in the meantime.
        llm.last_usage = {"output_tokens": 999, "served_by": "another-request"}
        pending.commit()
        self.assertEqual(store.recent_turns()[-1].meta["usage"], {"output_tokens": 1})
        # A reply that never completed has no usage of its own.
        cut = brain.begin("第二个问题")
        async for _ in cut.pieces():
            break
        cut.commit(heard="好的")
        self.assertEqual(store.recent_turns()[-1].meta["usage"], {})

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

    async def test_talking_during_distillation_keeps_the_session_open(self):
        _, store, llm, brain = self.make()
        await brain.ask("我们聊聊周末")
        original = llm.extract

        async def extract_while_they_keep_talking(system, prompt, schema):
            await brain.ask("记住，外婆对花生过敏")
            return await original(system, prompt, schema)

        llm.extract = extract_while_they_keep_talking
        llm.update = MemoryUpdate(
            summary="聊了周末", add=["周末有安排"], update=[], remove=[]
        )
        self.assertEqual(await brain.consolidate_due(force=True), 0)
        # Nothing was saved from the stale snapshot and the session is still open.
        self.assertEqual(store.memories(), [])
        self.assertFalse(store.get_session(1).consolidated)
        self.assertEqual(len(store.session_turns(1)), 4)
        llm.extract = original
        self.assertEqual(await brain.consolidate_due(force=True), 1)
        self.assertIn("外婆对花生过敏", llm.extractions[-1][1])

    async def test_memory_can_be_switched_off(self):
        _, store, llm, brain = self.make(memory_enabled=False)
        store.add_memory("主人叫一天", "manual")
        await brain.ask("记住我周五看牙医")
        system, _ = llm.requests[0]
        self.assertEqual(len(system), 1)
        self.assertIn("do not keep anything between conversations", system[0].text)
        self.assertNotIn("主人叫一天", system[0].text)
        self.assertNotIn("saved automatically", system[0].text)
        # Nothing is distilled or marked done, so enabling memory later still
        # finds the conversation.
        self.assertEqual(await brain.consolidate_due(force=True), 0)
        self.assertEqual(llm.extractions, [])
        self.assertFalse(store.get_session(1).consolidated)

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
        native = """来首歌 放点音乐 换一首 大声点 静音 关灯 开灯 把客厅的灯打开 空调调到26度
            明天早上七点叫我起床 今天多少度 明天会下雪吗 打开客厅的灯 播放周杰伦的歌
            今天天气怎么样 帮我定一个七点的闹钟 音量调到五十 请打开空调 暂停 下一首 我想听相声
            十分钟后提醒我关火 明天要带伞吗 空调关了 把电视关掉 放首歌 北京天气 我想听周杰伦""".split()
        native += ["turn off the lights", "play some jazz", "set an alarm for 7"]
        native += ["what's the weather like", "turn the living room light on"]
        model = """给我讲个笑话 请问量子计算是什么 为什么会下雨 继续 天气预报是怎么做出来的
            帮我想个周末计划 人为什么要定时吃饭 帮我写一首关于灯的诗 你觉得开灯睡觉好吗
            空调的工作原理是什么 讲讲电视的历史 请问今天是几号 我想听听你的看法""".split()
        model += ["what is the capital of France", "how does a timer chip work?"]
        for text in native:
            with self.subTest(text=text):
                self.assertEqual(engine.route(text)[0], ROUTE_NATIVE)
        for text in model:
            with self.subTest(text=text):
                self.assertEqual(engine.route(text)[0], ROUTE_MODEL)
        for text in ("小爱同学", "", "。"):
            self.assertEqual(engine.route(text)[0], ROUTE_IGNORE)
        self.assertEqual(engine.route("小爱同学，你觉得呢"), (ROUTE_MODEL, "你觉得呢"))

        keyword, _, _, _ = self.engine(mode="keyword", keywords=["请问", "请"])
        self.assertEqual(
            keyword.route("请问一加一等于几"), (ROUTE_MODEL, "一加一等于几")
        )
        self.assertEqual(keyword.route("给我讲个笑话")[0], ROUTE_NATIVE)
        self.assertEqual(keyword.route("请")[0], ROUTE_IGNORE)
        # A device command stays one even after a polite keyword.
        self.assertEqual(keyword.route("请打开空调")[0], ROUTE_NATIVE)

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

    async def test_apology_is_not_cut_off_by_our_own_muting(self):
        engine, speaker, llm, _ = self.engine()
        speaker.say_seconds = 0.7  # longer than the pause between mute attempts
        llm.replies = [LLMError("bad key")]
        await self.run_engine(engine)
        speaker.hear("你好吗")
        await self.settle(engine, speaker)
        self.assertEqual(speaker.said, ["抱歉，我现在联系不上Claude，请稍后再试。"])
        self.assertNotIn("cut", [kind for kind, _ in speaker.events])

    async def test_silence_from_the_model_is_a_failure(self):
        engine, speaker, llm, store = self.engine()
        llm.replies = ["", "   \n"]
        await self.run_engine(engine)
        speaker.hear("你好吗")
        await self.settle(engine, speaker)
        speaker.hear("在吗")
        await self.settle(engine, speaker)
        self.assertEqual(speaker.said, ["抱歉，我现在联系不上Claude，请稍后再试。"] * 2)
        self.assertEqual(engine.status()["answered"], 0)
        self.assertIn("no text", engine.status()["last_error"])
        self.assertEqual([t.role for t in store.recent_turns()], ["user", "user"])

    async def test_failures_before_and_while_speaking_are_recorded(self):
        engine, speaker, llm, store = self.engine(continuous=False)
        await self.run_engine(engine)

        # The speaker refuses to talk: nothing was heard, so nothing is logged
        # as said, and the loop goes on.
        async def refuse(text):
            raise RuntimeError("speaker offline")

        speaker.say = refuse
        speaker.hear("你好吗")
        await self.settle(engine, speaker)
        self.assertEqual(engine.status()["last_error"], "speaker offline")
        self.assertEqual([t.role for t in store.recent_turns()], ["user"])

        # The log folder disappears while running: the conversation continues.
        del speaker.say
        import shutil

        shutil.rmtree(store.transcript_dir)
        llm.replies = ["还在。"]
        speaker.hear("还在吗")
        await self.settle(engine, speaker)
        self.assertEqual(speaker.said, ["还在。"])
        self.assertTrue(list(store.transcript_dir.glob("*.md")))

    async def test_talk_over_while_handing_over_from_muting_is_not_lost(self):
        engine, speaker, llm, store = self.engine(continuous=False)
        release = asyncio.Event()
        interrupting = asyncio.Event()

        async def slow_interrupt():
            interrupting.set()
            await release.wait()

        speaker.interrupt = slow_interrupt
        speaker.say_seconds = 0.05
        llm.replies = ["这是很长的回答。" * 50]
        await self.run_engine(engine)
        speaker.hear("讲个故事")
        await interrupting.wait()
        await asyncio.sleep(0.02)  # the first words are ready, muting is stopping
        answer = engine._answer
        answer.cancel()  # what a second utterance does
        release.set()
        await asyncio.gather(answer, return_exceptions=True)
        self.assertTrue(answer.cancelled())
        self.assertLessEqual(len(speaker.said), 1)

    async def test_a_model_that_never_starts_is_given_up_on(self):
        engine, speaker, llm, store = self.engine(reply_timeout=0.05)
        llm.delay = 5.0  # a provider that accepted the request and stalls
        llm.replies = ["太晚了。"]
        await self.run_engine(engine)
        speaker.hear("你好吗")
        await self.settle(engine, speaker)
        self.assertEqual(speaker.said, ["抱歉，我现在联系不上Claude，请稍后再试。"])
        self.assertIn("did not start answering", engine.status()["last_error"])
        self.assertEqual(store.recent_turns()[0].meta["unanswered"], "failed")

    async def test_a_declined_question_is_not_sent_again(self):
        engine, speaker, llm, store = self.engine()
        llm.replies = [LLMRefused("declined"), "今天星期五。"]
        await self.run_engine(engine)
        speaker.hear("一个会被拒绝的问题")
        await self.settle(engine, speaker)
        speaker.hear("今天星期几")
        await self.settle(engine, speaker)
        self.assertEqual(speaker.said, ["这个问题我没办法回答。", "今天星期五。"])
        # The declined question stays in the log, marked, but the next request
        # goes out without it, so it cannot get the whole conversation declined.
        turns = store.recent_turns()
        self.assertEqual(turns[0].meta["unanswered"], "refused")
        _, messages = llm.requests[1]
        self.assertEqual(len(messages), 1)
        self.assertTrue(messages[0].text.endswith("今天星期几"))

    async def test_a_refusal_after_some_words_is_dropped_too(self):
        engine, speaker, llm, store = self.engine()
        original = llm.stream

        async def stream(system, messages):
            if len(llm.requests) == 0:
                llm.requests.append((system, messages))
                yield "让我想想。"
                raise LLMRefused("declined mid-answer")
            async for piece in original(system, messages):
                yield piece

        llm.stream = stream
        llm.replies = ["今天星期五。"]
        await self.run_engine(engine)
        speaker.hear("一个中途被拒绝的问题")
        await self.settle(engine, speaker)
        speaker.hear("今天星期几")
        await self.settle(engine, speaker)
        self.assertEqual(
            speaker.said, ["让我想想。", "这个问题我没办法回答。", "今天星期五。"]
        )
        turns = store.recent_turns()
        self.assertEqual([t.meta.get("unanswered") for t in turns[:2]], ["refused"] * 2)
        _, messages = llm.requests[1]
        self.assertEqual([m.role for m in messages], ["user"])
        self.assertNotIn("被拒绝", messages[0].text)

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
