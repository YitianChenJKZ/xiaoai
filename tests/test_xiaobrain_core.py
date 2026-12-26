"""Offline tests for xiaobrain's settings, storage, prompt, brain and engine."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import tempfile
import time
import unittest
from unittest.mock import patch
from pathlib import Path

import routing_phrases
from fakes.pdf import locked_pdf, tiny_pdf

from xiaobrain.brain import Brain, MemoryEdit, MemoryUpdate
from xiaobrain.config import Settings
from xiaobrain.documents import NotADocument, TooMuchText, document_text
from xiaobrain.engine import ROUTE_IGNORE, ROUTE_MODEL, ROUTE_NATIVE, Engine, _Outbox
from xiaobrain.llm.base import LLM, LLMError, LLMRefused
from xiaobrain.prompt import build_messages, build_system
from xiaobrain.speaker.base import Speaker, Utterance
from xiaobrain.store import DocumentTooLarge, Store, now_ms
from xiaobrain.text import (
    estimate_tokens,
    for_speech,
    said_by_then,
    speech_chunks,
    speech_seconds,
)

ROOT = Path(__file__).resolve().parent.parent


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

    async def say(self, text: str) -> bool:
        if not for_speech(text):
            return False  # as the real speaker: nothing in it for a voice
        self.events.append(("say", text))
        self.saying = text
        try:
            await asyncio.sleep(self.say_seconds)
        finally:
            self.saying = ""
        return True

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
            path.write_text("no_such_setting: 1\n")
            with self.assertRaises(ValueError):
                Settings.load(path, env={})
            with self.assertRaises(ValueError):
                Settings.load(None, env={"XIAOBRAIN_CONTINUOUS": "maybe"})

    def test_a_settings_file_keeps_what_was_typed(self):
        # YAML reads these as the numbers 394, 42798 and 8613800138000. A token,
        # a password and a phone number must stay what was typed.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.yaml"
            path.write_text(
                "admin_token: 06120612\n"
                "password: 00123456\n"
                "account: +8613800138000\n"
                "mi_did: 123456789\n"
                "device_name: 2024-01-01\n"
                "wake_word: 12:30\n"
                "continuous: off\n"
                "mute_native: Yes\n"
                "memory_enabled: 'no'\n"
                "max_tokens: '100'\n"
                "history_messages: 1_000\n"
                "session_idle_minutes: 3\n"
                "keywords: 嘿\n"
                "native_patterns: ['^(开灯|关灯)$', '音量.{0,4}大', 110]\n"
                "persona: |\n  第一行\n  第二行\n"
                "hardware: ~\n"
                "timezone:\n"
                "effort: default\n",
                encoding="utf-8",
            )
            typed = Settings.load(path, env={})
            self.assertEqual(
                (typed.admin_token, typed.password, typed.account, typed.mi_did),
                ("06120612", "00123456", "+8613800138000", "123456789"),
            )
            self.assertEqual(
                (typed.device_name, typed.wake_word), ("2024-01-01", "12:30")
            )
            self.assertEqual(
                (typed.continuous, typed.mute_native, typed.memory_enabled),
                (False, True, False),
            )
            self.assertEqual((typed.max_tokens, typed.history_messages), (100, 1000))
            self.assertEqual(typed.session_idle_minutes, 3.0)
            self.assertEqual(typed.keywords, ["嘿"])
            self.assertEqual(
                typed.native_patterns, ["^(开灯|关灯)$", "音量.{0,4}大", "110"]
            )
            self.assertEqual(typed.persona, "第一行\n第二行\n")
            self.assertEqual((typed.hardware, typed.timezone), ("", ""))
            # `default` leaves the effort to the provider; nothing is sent.
            self.assertEqual(typed.effort, "")
            mistakes = {
                "device_name: yes\n": "`device_name`: 'yes' reads as true or false",
                "continuous: maybe\n": "`continuous`: expected true or false",
                "continuous: 1\n": "`continuous`: expected true or false",
                "max_tokens: many\n": "`max_tokens`: expected a number",
                "max_tokens: 1.5\n": "`max_tokens`: expected a whole number",
                "reply_timeout: soon\n": "`reply_timeout`: expected a number",
                "reply_timeout: .nan\n": "reply_timeout must be a positive",
                "history_messages: 0\n": "history_messages must be at least 1",
                "keywords: {a: b}\n": "`keywords`: expected text, or a list",
                "keywords: [请, [问]]\n": "`keywords`: expected text, or a list",
                "persona: [a, b]\n": "`persona`: expected text",
                "yes: 1\nfoo: [1]\n": "unknown settings \\['foo', 'yes'\\]",
                "? [a, b]\n: c\n": "cannot be read as settings",
                "provider: [claude\n": "cannot be read as settings",
                "- just\n- a list\n": "expected a mapping",
                # YAML would read these as the password `Summer` and the token
                # `K7`, and nothing afterwards shows what went missing.
                "password: Summer #2024\n": "`password` has a # after its value",
                "admin_token: K7 #pQ9x2LmZ\n": "`admin_token` has a # after",
                "api_key: sk-ant-abc # the key\n": "`api_key` has a # after",
            }
            for text, message in mistakes.items():
                path.write_text(text, encoding="utf-8")
                with self.subTest(text), self.assertRaisesRegex(ValueError, message):
                    Settings.load(path, env={})
            # In quotes the # is part of the value, and other settings may
            # have a comment after them.
            path.write_text(
                'password: "Summer #2024"\n'
                "admin_token: 'K7 #pQ9x2LmZ'\n"
                "timezone: Asia/Shanghai   # where the speaker is\n"
                "api_key:   # not set here\n",
                encoding="utf-8",
            )
            quoted = Settings.load(path, env={})
            self.assertEqual(
                (quoted.password, quoted.admin_token, quoted.timezone, quoted.api_key),
                ("Summer #2024", "K7 #pQ9x2LmZ", "Asia/Shanghai", ""),
            )
            # JSON has types of its own, and they are respected.
            path = Path(tmp) / "c.json"
            path.write_text(
                '{"mi_did": 123456789, "continuous": false, "max_tokens": 100,'
                ' "session_idle_minutes": 3, "keywords": ["嘿"], "admin_token": "06120612"}',
                encoding="utf-8",
            )
            typed = Settings.load(path, env={})
            self.assertEqual(
                (typed.mi_did, typed.continuous, typed.max_tokens, typed.admin_token),
                ("123456789", False, 100, "06120612"),
            )
            self.assertEqual(
                (typed.session_idle_minutes, typed.keywords), (3.0, ["嘿"])
            )
            for text in (
                '{"device_name": 1.5}',
                '{"mi_did": ["12345"]}',
                '{"max_tokens": "many"}',
                "{broken",
            ):
                path.write_text(text)
                with self.subTest(text), self.assertRaises(ValueError):
                    Settings.load(path, env={})
            # JSON's own false is `admin_token: off` once more: the page stays
            # off and the speaker starts.
            for word in ("true", "false"):
                path.write_text('{"admin_token": %s}' % word)
                with self.subTest(word):
                    loaded = Settings.load(path, env={})
                    self.assertEqual(loaded.admin_token, word)
                    self.assertIn("reads as a switch", loaded.admin_token_problem)

    def test_an_admin_token_that_is_not_text_keeps_only_the_admin_page_off(self):
        # A slip in this one setting must never stop the speaker, whatever
        # was written; what is no token opens nothing and says why, without
        # repeating what was written.
        files = {
            "xiaobrain.yaml": (
                "admin_token: [home-2024-Secret]\n",
                "admin_token: {home-2024-Secret}\n",
                "admin_token: {home: 2024-Secret}\n",
                "admin_token:\n  - home-2024-Secret\n",
            ),
            "xiaobrain.json": (
                '{"admin_token": ["home-2024-Secret"]}',
                '{"admin_token": {"home": "2024-Secret"}}',
                '{"admin_token": 1.5}',
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, texts in files.items():
                for text in texts:
                    path = Path(tmp) / name
                    path.write_text(text, encoding="utf-8")
                    with self.subTest(text):
                        loaded = Settings.load(path, env={})
                        self.assertIn("is not text", loaded.admin_token_problem)
                        self.assertNotIn("Secret", loaded.admin_token_problem)
            # A whole number in JSON has one way to be written, and is a token.
            path = Path(tmp) / "xiaobrain.json"
            for word in ("disabled", "Inactive"):
                off = Settings(admin_token=word)
                self.assertIn("reads as a switch", off.admin_token_problem)
            path.write_text('{"admin_token": 12345678}')
            loaded = Settings.load(path, env={})
            self.assertEqual(
                (loaded.admin_token, loaded.admin_token_problem), ("12345678", "")
            )

    def test_a_mistake_next_to_a_secret_does_not_print_it(self):
        # The message goes to a terminal, a container log or the journal.
        slips = {
            # Text that YAML cannot read without quotes.
            "password: @home-2024-Secret\nprovider: claude\n": "line 1, column 11",
            "provider: claude\napi_key: !sk-ant-Secret key\n": "cannot be read",
            "admin_token: *home-2024-Secret\n": "line 1",
            "password: home: 2024-Secret\n": "line 1",
            # Text that YAML reads as a list or a mapping.
            "password: [home-2024-Secret]\n": "`password`: expected text",
            "password: {home-2024-Secret}\n": "`password`: expected text",
            # An anchor or a tag: YAML would take the value for something else
            # (`&Home2024` alone is no password at all) without a word.
            "password: &home-2024-Secret\n": "`password` starts with a character",
            "password: &home 2024-Secret\n": "`password` starts with a character",
            "admin_token: &home 2024-Secret\n": "`admin_token` starts with",
            "api_key: !!str sk-ant-Secret\n": "`api_key` starts with a character",
            "api_key: [sk-ant-Secret, two]\n": "`api_key`: expected text",
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "xiaobrain.yaml"
            for text, expected in slips.items():
                path.write_text(text, encoding="utf-8")
                with self.subTest(text):
                    with self.assertRaises(ValueError) as caught:
                        Settings.load(path, env={})
                    message = str(caught.exception)
                    self.assertIn(expected, message)
                    self.assertIn("quotes", message)
                    self.assertNotIn("Secret", message)
            # Where the value ends up in a place of its own: a tag with a
            # quote in it, a key that swallowed it, a tag that converts it.
            for text in (
                "password: !Don'tSecret\n",
                "{password:Secret}\n",
                "{password:Secret2024}\n",
                "password: !!int Secret\n",
                "password: !!bool Secret\n",
                "password: !!timestamp Secret\n",
                "api_base: [https://bob:Secret@gw.example/v1]\n",
            ):
                path.write_text(text, encoding="utf-8")
                with self.subTest(text):
                    with self.assertRaises(ValueError) as caught:
                        Settings.load(path, env={})
                    self.assertNotIn("secret", str(caught.exception).lower())
            # Whatever the editor puts first in the file.
            for coding in ("utf-8", "utf-8-sig", "utf-16"):
                for text in ("password: home #Secret\n", "password: &Secret\n"):
                    path.write_bytes(text.encode(coding))
                    with self.subTest(text, coding=coding):
                        with self.assertRaisesRegex(ValueError, "`password`"):
                            Settings.load(path, env={})
            # What is not a secret is still shown, which is what helps.
            path.write_text("max_tokens: many\n")
            with self.assertRaisesRegex(ValueError, "got 'many'"):
                Settings.load(path, env={})

    def test_the_model_address_has_to_be_one(self):
        # Before any client is built from it: the HTTP library answers a slip
        # with fifty lines of traceback. The value may carry a password.
        for bad in (
            "http://user:S3cretPw@127.0.0.1:notaport/",
            "gateway.example/v1",
            "ftp://gateway.example/v1",
            "https://",
            "http://[::1/v1",
            "https://gateway.example/v1\tpasted",
            "https://gate way.example/v1",
            "http://bob:20#S3cretPw@gateway.example/v1",
            "http://bob:20/S3cretPw@gateway.example/v1",
        ):
            with self.subTest(bad):
                with self.assertRaises(ValueError) as caught:
                    Settings.load(env={"XIAOBRAIN_API_BASE": bad})
                self.assertRegex(str(caught.exception), "api_base (is not|has an @)")
                self.assertNotIn("S3cretPw", str(caught.exception))
        for fine in (
            "https://gateway.example/v1",
            "http://127.0.0.1:8080",
            "http://[::1]:8080/v1",
            "https://family:p@ss W0rd@gateway.example:8443/v1/",
        ):
            with self.subTest(fine):
                loaded = Settings.load(env={"XIAOBRAIN_API_BASE": fine})
                self.assertEqual(loaded.api_base, fine)

    def test_the_example_file_lists_every_setting(self):
        example = (ROOT / "xiaobrain.yaml.example").read_text(encoding="utf-8")
        listed = set(re.findall(r"(?m)^#? ?([a-z_]+):", example))
        self.assertEqual(listed, {f.name for f in dataclasses.fields(Settings)})
        loaded = Settings.load(ROOT / "xiaobrain.yaml.example", env={})
        self.assertEqual(
            (loaded.provider, loaded.timezone, loaded.continuous, loaded.admin_port),
            ("claude", "Asia/Shanghai", True, 8080),
        )
        self.assertEqual(loaded.keywords, ["请问", "请", "帮我"])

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
        # The commas Chinese is typed with separate keywords too: one keyword
        # "请问，请，帮我" would never match anything that is said.
        for typed in (
            "请问,请, 帮我",
            "请问，请，帮我",
            "请问、请、帮我",
            "请问， 请、帮我,",
        ):
            with self.subTest(typed):
                self.assertEqual(
                    load(XIAOBRAIN_KEYWORDS=typed).keywords, ["请问", "请", "帮我"]
                )
        # The same slip in a file, where a Chinese keyboard also turns the
        # commas of a YAML list into text.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "xiaobrain.yaml"
            for typed in (
                "keywords: 请问，请，帮我\n",
                "keywords: 请问, 请, 帮我\n",
                "keywords: [请问，请，帮我]\n",
                "keywords: [请问, 请、帮我]\n",
                "keywords:\n  - 请问\n  - 请，帮我\n",
                "keywords: |\n  请问\n  请\n  帮我\n",
            ):
                path.write_text("mode: keyword\n" + typed, encoding="utf-8")
                with self.subTest(typed):
                    self.assertEqual(
                        Settings.load(path, env={}).keywords, ["请问", "请", "帮我"]
                    )
        self.assertEqual(
            Settings(keywords="hey claude, ok claude").keywords,
            ["hey claude", "ok claude"],
        )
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
            "XIAOBRAIN_KEYWORDS": ('["oops', "not a valid JSON array"),
            # A value that starts with a bracket is a JSON array and nothing
            # else: a mistyped array taken for a pattern would be a character
            # class that matches nearly everything said. The message says how
            # to write a pattern that begins with a bracket.
            "XIAOBRAIN_NATIVE_PATTERNS ": (
                "[开关]灯\n^睡觉模式$",
                r'read as a JSON array.*such as \["\[开关\]灯", "\^晚安\$"\]',
            ),
            "XIAOBRAIN_NATIVE_PATTERNS  ": ("['开灯', '关灯']", "read as a JSON array"),
            "XIAOBRAIN_KEYWORDS ": ("[小爱]\n请问", "read as a JSON array"),
        }
        for name, (value, message) in problems.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                load(**{name.strip(): value})
        self.assertEqual(load(XIAOBRAIN_NATIVE_PATTERNS="[]").native_patterns, [])
        in_json = load(XIAOBRAIN_NATIVE_PATTERNS='["[开关]灯", "^睡觉模式$"]')
        self.assertEqual(in_json.native_patterns, ["[开关]灯", "^睡觉模式$"])
        # A bracket further on is no array.
        later = load(XIAOBRAIN_NATIVE_PATTERNS="^睡觉模式$\n[开关]灯")
        self.assertEqual(later.native_patterns, ["^睡觉模式$", "[开关]灯"])

    def test_a_token_that_cannot_protect_the_page_keeps_it_off(self):
        # `off` written to switch the page off must not become the token
        # "off", and a token that is guessed in a moment is none: wrong
        # guesses are not slowed down. Neither is a reason for the speaker
        # not to start, so the settings load and say what is wrong.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "xiaobrain.yaml"
            for word in ("off", "OFF", "false", "no", "0", "on", "yes", "1", "true"):
                sources = {
                    "environment": lambda: Settings.load(
                        env={"XIAOBRAIN_ADMIN_TOKEN": word}
                    ),
                    "file": lambda: Settings.load(path, env={}),
                    "quoted in the file": lambda: Settings.load(path, env={}),
                }
                for source, load in sources.items():
                    quote = '"' if source.startswith("quoted") else ""
                    path.write_text(f"admin_token: {quote}{word}{quote}\n")
                    with self.subTest(word=word, source=source):
                        loaded = load()
                        self.assertEqual(loaded.admin_token, word)
                        self.assertIn("reads as a switch", loaded.admin_token_problem)
                        # The message is shown to whoever opens the page.
                        self.assertNotIn(repr(word), loaded.admin_token_problem)
            for short in ("abc123", "1234567", "芝麻开门"):
                with self.subTest(short):
                    loaded = Settings.load(env={"XIAOBRAIN_ADMIN_TOKEN": short})
                    self.assertIn("shorter than 8", loaded.admin_token_problem)
            for fine in ("", "06120612", "s3cret-token", "  芝麻开门 ключ\n"):
                with self.subTest(fine):
                    loaded = Settings.load(env={"XIAOBRAIN_ADMIN_TOKEN": fine})
                    self.assertEqual(loaded.admin_token_problem, "")

    def test_mistakes_are_named_at_start(self):
        mistakes = {
            "timezone": ({"timezone": "Asia/Beijing"}, "not an IANA zone name"),
            "regex": (
                {"native_patterns": ["^(开灯"]},
                "native_patterns: .* not a valid",
            ),
            "port": ({"admin_port": 70000}, "admin_port must be 0 to 65535"),
            "timeout": ({"reply_timeout": 0}, "reply_timeout must be a positive"),
            "endless": ({"poll_interval": float("inf")}, "poll_interval must be"),
            "budget": ({"document_token_budget": -1}, "must be at least 0"),
            # A key from a settings file outranks the SDK's own variable, so a
            # provider switched on the command line must not get the other's key.
            "claude key to openai": (
                {"provider": "openai", "api_key": "sk-ant-abc"},
                "a key for claude",
            ),
            "openai key to claude": (
                {"provider": "claude", "api_key": "sk-proj-abc"},
                "a key for openai",
            ),
        }
        for label, (options, message) in mistakes.items():
            with self.subTest(label), self.assertRaisesRegex(ValueError, message):
                Settings(**options)
        self.assertEqual(Settings(timezone="Europe/London").timezone, "Europe/London")
        self.assertEqual(Settings(api_key="sk-ant-abc").api_key, "sk-ant-abc")
        self.assertEqual(Settings(api_key="test").api_key, "test")
        # A gateway in front of the provider hands out keys of its own, which
        # look like anything; only an unmistakable key without `api_base` counts.
        self.assertEqual(Settings(api_key="sk-gateway-1").api_key, "sk-gateway-1")
        relayed = Settings(api_key="sk-proj-abc", api_base="https://gateway.example")
        self.assertEqual(relayed.api_key, "sk-proj-abc")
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

    def test_what_was_said_when_talked_over(self):
        text = "天是蓝的。因为空气散射蓝光，红光穿过去了。你还想知道什么？"
        self.assertEqual(said_by_then(text, 0.0), "天是蓝的。")
        self.assertEqual(
            said_by_then(text, 2.0), "天是蓝的。因为空气散射蓝光，红光穿过去了。"
        )
        self.assertEqual(said_by_then(text, 60.0), text)
        self.assertEqual(said_by_then("no marks at all", 0.0), "no marks at all")

    async def test_a_reply_that_is_soon_complete_is_one_piece(self):
        # Between two calls to a real speaker there are seconds of silence.
        outbox = _Outbox()
        outbox.put("第一句。")
        asyncio.get_running_loop().call_later(0.02, outbox.put, "第二句。")
        asyncio.get_running_loop().call_later(0.04, outbox.finish)
        await outbox.gather(5.0)
        self.assertEqual(await outbox.take(), "第一句。第二句。")
        # A slow one is begun with what there is.
        slow = _Outbox()
        slow.put("第一句。")
        await slow.gather(0.02)
        self.assertEqual(await slow.take(), "第一句。")

    async def test_lettered_options_stay_whole(self):
        text = "Which city?\nA. Paris\nB. London\nC. Rome"
        for size in (1, 3, 6, len(text)):
            deltas = [text[i : i + size] for i in range(0, len(text), size)]
            pieces = await self.chunks(deltas)
            with self.subTest(size=size, pieces=pieces):
                self.assertEqual(
                    "".join(pieces).replace("\n", ""), text.replace("\n", "")
                )
                self.assertNotIn("A.", [piece.strip() for piece in pieces])
        self.assertEqual(for_speech("**1. 先烧水**"), "1，先烧水")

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

    async def test_chunks_follow_the_stream(self):
        hotel = "The total for three nights at the hotel with breakfast included comes to 1,"
        party = "这个活动从今天上午九点开始一直持续到晚上很晚的时候大概会到11:"
        streams = {
            # The rest of a number may still be on its way.
            "number at the end of a chunk": (
                [hotel, "250 dollars."],
                [hotel + "250 dollars."],
            ),
            "time at the end of a chunk": (
                [party, "30 结束。"],
                [party + "30 结束。"],
            ),
            # A question mark inside a link is not the end of a sentence.
            "query string": (
                ["官网是https://x.y/a?b=1&c=2。好的。"],
                ["官网是https://x.y/a?b=1&c=2。好的。"],
            ),
            "link split by the stream": (
                ["see http://a.b/c?", "d=1 for more. Done!"],
                ["see http://a.b/c?d=1 for more. Done!"],
            ),
            "a real question": (["Really?", " Yes."], ["Really?", " Yes."]),
            # Not at the colon of its own "https:" either, also when the
            # slashes have not arrived yet.
            # The number of an item stays with its item, also inside a line.
            "list in one line": (
                ["我有三个建议：1. 多喝水；2. 多运动；3. 早点睡。"],
                ["我有三个建议：1. 多喝水；2. 多运动；3. 早点睡。"],
            ),
            "list in one line, as it streams": (
                ["我有三个建议：1", ". 多喝", "水；2. 多运动；3. ", "早点睡。然后呢"],
                ["我有三个建议：1. 多喝水；2. 多运动；", "3. 早点睡。", "然后呢"],
            ),
            "lettered list": (
                ["选一个：a. 苹果 b. 香蕉。", "好吗？"],
                ["选一个：a. 苹果 b. 香蕉。", "好吗？"],
            ),
            "a year ends a sentence": (
                ["Apollo 11 landed in 1969. ", "It was July."],
                ["Apollo 11 landed in 1969.", " It was July."],
            ),
            "a decimal ends a sentence": (
                ["Pi is about 3.14. ", "Good enough."],
                ["Pi is about 3.14.", " Good enough."],
            ),
            "link whose scheme ends a delta": (
                ["x" * 60 + " https:", "//a.b/c d"],
                ["x" * 60 + " https://a.b/c d"],
            ),
            "link in one delta": (
                ["x" * 60 + " https://a.b/c d"],
                ["x" * 60 + " https://a.b/c d"],
            ),
            "link late in a long sentence": (
                ["You can find the full manual and the warranty terms on the "]
                + [
                    "official support site at https://www.mi.com/global/support/ today."
                ],
                [
                    "You can find the full manual and the warranty terms on the "
                    "official support site at https://www.mi.com/global/support/ today."
                ],
            ),
            # The number of a list item stays with its item.
            "numbered list": (
                ["步骤如下：\n1. 先", "烧水\n2. 再下面\n", "3. 最后调味"],
                ["步骤如下：\n", "1. 先烧水\n2. 再下面\n", "3. 最后调味"],
            ),
            "a number ending a sentence": (
                ["The answer is 5. ", "Then we go."],
                ["The answer is 5.", " Then we go."],
            ),
            "ascii marks in chinese": (
                ["真的吗?我", "不知道!好吧"],
                ["真的吗?", "我不知道!", "好吧"],
            ),
        }
        for label, (deltas, pieces) in streams.items():
            with self.subTest(label):
                self.assertEqual(await self.chunks(deltas), pieces)
        # Text without any punctuation still reaches the speaker in pieces.
        endless = "字" * 700
        pieces = await self.chunks([endless])
        self.assertEqual("".join(pieces), endless)
        self.assertGreater(len(pieces), 2)
        self.assertLessEqual(max(map(len, pieces)), 240)
        words = "word " * 200
        pieces = await self.chunks([words])
        self.assertEqual("".join(pieces), words)
        self.assertTrue(all(piece.endswith(" ") for piece in pieces))
        # A gateway that does not stream delivers the whole reply at once: it
        # still reaches the speaker a few sentences at a time.
        reply = (
            "今天的安排是这样的，上午去看牙医。下午三点半接孩子！晚上吃饺子，好吗？"
            * 60
        )
        pieces = await self.chunks([reply])
        self.assertEqual("".join(pieces), reply)
        self.assertLessEqual(max(map(len, pieces)), 240)
        self.assertTrue(all(piece[-1] in "。！？" for piece in pieces))
        # ... and quickly, also when it is nothing but question marks in a link.
        start = time.perf_counter()
        await self.chunks(["http://a/" + "??" * 20_000])
        self.assertLess(time.perf_counter() - start, 3.0)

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
            "# 标题\n> 引用\n1. 第一步\n2. 第二步": "标题，引用，1，第一步，2，第二步",
            # A list is not a product, and a star next to Chinese is emphasis.
            "* 鸡蛋 2\n* 3 勺糖": "鸡蛋 2，3 勺糖",
            "重点是*这个*词": "重点是这个词",
            "a*b 和 3 * 4": "a*b 和 3乘以4",
            # A table is read cell by cell; its rule and other rules say nothing.
            "| 名称 | 价格 |\n| --- | --- |\n| 苹果 | 3元 |": "名称，价格，苹果，3元",
            "第一段\n\n---\n\n第二段": "第一段，第二段",
            "温度是 -5 ~ 3 度": "温度是 -5到3 度",
            "Line one\nLine two": "Line one, Line two",
            # A line break is a pause, unless the line already ends in one.
            "步骤如下：\n1. 先烧水。\n2. 再下面\n3. 最后调味": "步骤如下：1，先烧水。2，再下面，3，最后调味",
            # A number that opens the answer is the answer, not a list mark.
            "1969. Apollo 11 landed in July.": "1969, Apollo 11 landed in July.",
            "2024. 那一年发生了很多事。": "2024，那一年发生了很多事。",
            # A list written in one line.
            "我有三个建议：1. 多喝水；2. 多运动；3. 早点睡。": "我有三个建议：1，多喝水；2，多运动；3，早点睡。",
            "Three things: 1. water; 2. sleep.": "Three things: 1, water; 2, sleep.",
            "一共3.5公斤，12:30 到。": "一共3.5公斤，12:30 到。",
            # Marks alone are not speech.
            "……": "",
            "？": "",
            "😊": "",
            "”": "",
            "[](https://x.y/z)": "",
            "他说：“你好。”": "他说：“你好。”",
            "First point.\nSecond point": "First point. Second point",
            "https://only.a/link": "",
        }
        for written, heard in spoken.items():
            with self.subTest(written):
                self.assertEqual(for_speech(written), heard)
        self.assertAlmostEqual(speech_seconds("你好世界你好世界一"), 2.0)

    def test_cleaning_stays_quick_on_odd_text(self):
        # It runs on the loop that is listening to the speaker, so no input may
        # make it crawl: each of these took minutes with unbounded patterns.
        odd = {
            "spaces": "a" + " " * 200_000 + "b",
            "brackets": "[" * 100_000,
            "stars": "**a " * 50_000,
            "ticks": "`" * 200_000,
            "pipes": "|" * 200_000,
            "dashes": "-" * 200_000 + "x",
            "links": "[a](" * 50_000,
            "strikes": "~~a " * 50_000,
            "emphasis": " *a" * 60_000,
        }
        for label, text in odd.items():
            with self.subTest(label):
                start = time.perf_counter()
                for_speech(text)
                self.assertLess(time.perf_counter() - start, 3.0)

    def test_estimates(self):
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

    def test_protected_pdfs(self):
        # Statements, forms and manuals are often encrypted only against
        # printing or copying and open without a password.
        for algorithm in ("RC4-128", "AES-256"):
            with self.subTest(algorithm):
                self.assertEqual(
                    document_text(locked_pdf("Bins go out on Tuesday", "", algorithm)),
                    "Bins go out on Tuesday",
                )
                with self.assertRaisesRegex(NotADocument, "needs a password"):
                    document_text(locked_pdf("Secret", "hunter2", algorithm))

    def test_text_over_the_limit_is_refused_by_its_size(self):
        text = "很久很久以前，有一个小村庄。" * 1000
        self.assertEqual(document_text(text.encode(), max_chars=len(text)), text)
        for limit in (len(text) - 1, 100):
            with self.assertRaisesRegex(TooMuchText, "more text than can be kept"):
                document_text(text.encode(), max_chars=limit)
        # Megabytes are counted without a list of every character.
        book = "很久很久以前，有一个小村庄。" * 400_000
        started = time.perf_counter()
        self.assertEqual(estimate_tokens(book), len(book))
        self.assertLess(time.perf_counter() - started, 2.0)

    def test_reading_stops_when_a_pdf_holds_too_much(self):
        # A small file can expand into more text than any budget allows.
        pdf = tiny_pdf("x" * 400)
        self.assertEqual(len(document_text(pdf, max_chars=400)), 400)
        with self.assertRaisesRegex(NotADocument, "more text than can be kept"):
            document_text(pdf, max_chars=399)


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

    async def test_a_declined_question_is_not_sent_again(self):
        _, store, llm, brain = self.make()
        await brain.ask("今天星期几")
        # Talked over before the provider got as far as declining it.
        brain.begin("一个会被拒绝的问题").commit(heard="")
        llm.replies = [LLMRefused("declined")]
        with self.assertRaises(LLMRefused):
            await brain.ask("算了，明天呢")
        _, declined = llm.requests[-1]
        self.assertIn("一个会被拒绝的问题", declined[-1].text)
        self.assertIn("算了，明天呢", declined[-1].text)
        # Either may have been the reason, so neither is sent again; what was
        # answered before stays.
        await brain.ask("你好")
        _, messages = llm.requests[-1]
        self.assertEqual([m.role for m in messages], ["user", "assistant", "user"])
        self.assertTrue(messages[0].text.endswith("今天星期几"))
        self.assertTrue(messages[2].text.endswith("你好"))
        marks = {t.text: t.meta.get("unanswered") for t in store.recent_turns()}
        self.assertEqual(
            (marks["一个会被拒绝的问题"], marks["算了，明天呢"], marks["你好"]),
            ("refused", "refused", None),
        )

    async def test_an_answer_cut_short_before_a_refusal_is_set_aside(self):
        _, store, llm, brain = self.make()
        await brain.ask("今天星期几")
        cut = brain.begin("讲讲那件事")
        async for _ in cut.pieces():
            break
        cut.commit(heard="好的")  # the first words were heard, then: talked over
        llm.replies = [LLMRefused("declined")]
        with self.assertRaises(LLMRefused):
            await brain.ask("接着说")
        await brain.ask("你好")
        sent = " ".join(m.text for m in llm.requests[-1][1])
        self.assertIn("今天星期几", sent)
        self.assertNotIn("讲讲那件事", sent)
        self.assertNotIn("接着说", sent)
        # Only the declined question is marked. The exchange before it is
        # merely not replayed: it still counts for memory.
        marks = {t.text: t.meta.get("unanswered") for t in store.recent_turns()}
        self.assertEqual((marks["接着说"], marks["讲讲那件事"]), ("refused", None))
        # It is written on the turns, so a restart does not bring them back.
        llm.replies = []
        restarted = Brain(brain.settings, store, llm)
        await restarted.ask("还在吗")
        self.assertNotIn("讲讲那件事", " ".join(m.text for m in llm.requests[-1][1]))
        llm.update = MemoryUpdate(summary="s", add=[], update=[], remove=[])
        await brain.consolidate_due(force=True)
        self.assertIn("讲讲那件事", llm.extractions[-1][1])
        self.assertNotIn("接着说", llm.extractions[-1][1])

    async def test_two_refusals_in_a_row_start_the_conversation_afresh(self):
        _, store, llm, brain = self.make()
        await brain.ask("第一个问题")
        llm.replies = [LLMRefused("declined")]
        with self.assertRaises(LLMRefused):
            await brain.ask("第二个问题")
        # One refusal is about the question: the conversation goes on.
        await brain.ask("第三个问题")
        self.assertEqual(len(llm.requests[-1][1]), 3)
        llm.replies = [LLMRefused("declined"), LLMRefused("declined")]
        with self.assertRaises(LLMRefused):
            await brain.ask("第四个问题")
        with self.assertLogs("xiaobrain.brain", "WARNING"):
            with self.assertRaises(LLMRefused):
                await brain.ask("第五个问题")
        # Twice in a row it is the conversation: the next question goes alone.
        await brain.ask("第六个问题")
        _, messages = llm.requests[-1]
        self.assertEqual(len(messages), 1)
        self.assertTrue(messages[0].text.endswith("第六个问题"))
        # Nothing was lost from the log, and the conversation continues from here.
        self.assertEqual(len({t.session_id for t in store.recent_turns()}), 1)
        await brain.ask("第七个问题")
        self.assertEqual(len(llm.requests[-1][1]), 3)

    async def test_a_conversation_with_nothing_answered_is_not_distilled(self):
        _, store, llm, brain = self.make()
        llm.replies = [LLMError("down"), LLMRefused("declined")]
        for question in ("你好", "在吗"):
            with self.assertRaises(LLMError):
                await brain.ask(question)
        # Nothing to learn from: closed without asking the model, and without
        # a summary that would push real ones out of the prompt.
        self.assertEqual(await brain.consolidate_due(force=True), 1)
        self.assertEqual(llm.extractions, [])
        self.assertTrue(store.get_session(1).consolidated)
        self.assertEqual(store.recent_summaries(5), [])

    async def test_memories_changed_during_distillation_stay_as_the_owner_left_them(
        self,
    ):
        _, store, llm, brain = self.make()
        kept = store.add_memory("主人喜欢喝咖啡", "manual")
        edited = store.add_memory("主人住在上海", "manual")
        removed = store.add_memory("主人养了一只狗", "manual")
        corrected = store.add_memory("主人属龙", "manual")
        await brain.ask("我搬到北京了")
        original = llm.extract

        async def extract_while_the_owner_edits(system, prompt, schema):
            store.update_memory(edited, "主人住在北京朝阳区")
            store.remove_memory(removed)
            store.update_memory(corrected, "主人属蛇")
            return await original(system, prompt, schema)

        llm.extract = extract_while_the_owner_edits
        llm.update = MemoryUpdate(
            summary="主人搬家了。",
            add=["主人搬到了北京"],
            update=[
                MemoryEdit(id=kept, text="主人喜欢喝咖啡和茶"),
                MemoryEdit(id=edited, text="主人住在北京"),
                MemoryEdit(id=removed, text="主人养了一只猫"),
            ],
            remove=[corrected],
        )
        self.assertEqual(await brain.consolidate_due(force=True), 1)
        self.assertEqual(
            [m.text for m in store.memories()],
            ["主人喜欢喝咖啡和茶", "主人住在北京朝阳区", "主人属蛇", "主人搬到了北京"],
        )

    async def test_distill_says_what_happened_to_each_conversation(self):
        _, store, llm, brain = self.make()

        def report(distilled=0, failed=0, in_use=0, memory_enabled=True):
            return {
                "memory_enabled": memory_enabled,
                "distilled": distilled,
                "failed": failed,
                "in_use": in_use,
            }

        pending = brain.begin("记住我喜欢喝茶")
        self.assertEqual(await brain.distill(force=True), report(in_use=1))
        async for _ in pending.pieces():
            pass
        pending.commit()
        llm.update = LLMError("down")
        with self.assertLogs("xiaobrain.brain", "WARNING"):
            self.assertEqual(await brain.distill(force=True), report(failed=1))
        llm.update = MemoryUpdate(
            summary="s", add=["主人喜欢喝茶"], update=[], remove=[]
        )
        self.assertEqual(await brain.distill(force=True), report(distilled=1))
        self.assertEqual(await brain.distill(force=True), report())
        brain.settings.memory_enabled = False
        await brain.ask("又一次对话")
        self.assertEqual(await brain.distill(force=True), report(memory_enabled=False))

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
        # Said while music plays or a device is in use; sending one of these
        # to the model would pause the music and answer that it cannot do it.
        native += (
            """暂停播放 暂停音乐 继续播放音乐 停止播放音乐 下一首歌 上一首歌 定时十分钟
            下雨了吗 再来一首 换首歌 循环播放 放周杰伦的歌 听周杰伦的歌 关卧室的灯
            开客厅灯 十分钟后关灯 调大音量 计时五分钟 明天八点钟叫我 今天冷吗 今天有雨吗
            放小猪佩奇 半小时后关空调 把灯关了 空调调到二十六度 灯调亮一点 关空调 开电视
            声音小一点 音量大一点 播放音乐 放一首歌 来一首周杰伦的歌 单曲循环 切歌 停 别说了
            继续播放 上一首 明天下雨吗 外面冷吗 设个闹钟 七点叫我 半小时后提醒我 关一下灯
            打开电视 关闭空调 把音量调小 放个故事 听广播 播放新闻""".split()
        )
        # A title may hold the words of a question; a polite command ends in
        # 吗; and only the speaker knows what is playing or whether a light is on.
        native += """播放哪吒 播放十万个为什么 我想听历史故事 播放你还要我怎样 播放哪吒的故事
            能把灯关了吗 声音能大一点吗 把灯调暗一点可以吗 灯关了吗 空调开着吗 可以打开灯吗
            能帮我打开空调吗 麻烦关一下灯 下一集 上一集 换个歌 跳过 快进 重播 接着放
            再大一点 大一点 小一点 响一点 太大声了 音量三十 三十分钟后停止播放 半小时后关机
            想听周杰伦的歌 随便放首歌 这是什么歌 这是谁唱的 二十分钟后关电视 八点开窗帘""".split()
        native += ["turn off the lights", "play some jazz", "set an alarm for 7"]
        native += ["what's the weather like", "turn the living room light on"]
        native += ["set a timer for ten minutes", "remind me to call mom", "volume up"]
        native += ["turn up the volume", "will it rain tomorrow", "lights off", "next"]
        native += ["next song", "pause"]
        model = """给我讲个笑话 请问量子计算是什么 为什么会下雨 继续 天气预报是怎么做出来的
            帮我想个周末计划 人为什么要定时吃饭 帮我写一首关于灯的诗 你觉得开灯睡觉好吗
            空调的工作原理是什么 讲讲电视的历史 请问今天是几号 我想听听你的看法""".split()
        # Questions that only mention a device, music or the weather.
        model += """来聊聊天吧 放假去哪里玩好 我想听你讲讲三国 听音乐对胎儿好吗
            关灯玩手机伤眼睛吗 放下手机对孩子有什么好处 今天我们学了为人民服务 你是谁
            讲一个睡前故事 你记得我叫什么吗 推荐一本书 怎么做红烧肉 再说一遍 放心吧我没事
            放弃很容易吗 听说你很聪明 关于灯的历史讲一讲 打开心扉的方法是什么
            空调和风扇哪个省电 声音是怎么传播的 提醒一下我们刚才聊到哪了 你会唱歌吗
            讲讲周杰伦 放松的方法有哪些 停止内耗有什么办法""".split()
        # Follow-ups that are as natural after a joke as after a song, a
        # statement that merely has a time and a verb in it, and follow-ups in
        # a conversation about cooking or about the assistant itself.
        model += """再来一个 下一个 换一个 换个故事 再来一遍 我明天三点开会 美联储会调高利率吗
            放多少盐 放几勺糖 放冰箱能保存多久 放葱还是放蒜 听说你会讲故事 听说你会唱歌
            来聊聊音乐 我想听详细一点的 我想听更多 大声朗读有什么好处 三点开会
            睡觉前要关空调吗 来点建议 你喜欢什么音乐""".split()
        model += ["what is the capital of France", "how does a timer chip work?"]
        model += ["is the weather forecast science reliable in general", "who are you"]
        model += ["explain how alarms evolved", "tell me a joke", "next question"]
        model += ["play a word game with me"]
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

    def test_routing_of_collected_phrases(self):
        engine, _, _, _ = self.engine()
        self.assertGreater(len(routing_phrases.NATIVE), 150)
        self.assertGreater(len(routing_phrases.MODEL), 100)
        for text in routing_phrases.NATIVE:
            with self.subTest(text=text):
                self.assertEqual(engine.route(text)[0], ROUTE_NATIVE)
        for text in routing_phrases.MODEL:
            with self.subTest(text=text):
                self.assertEqual(engine.route(text)[0], ROUTE_MODEL)

    async def routed(self, engine, store, text, plays=False):
        await engine.handle(Utterance(text, now_ms(), "好的", native_action=plays))
        await engine.idle()
        return store.recent_utterances(1)[0]["route"]

    async def test_what_the_speaker_played_decides_when_the_wording_does_not(self):
        # No pattern knows a bare title, and "再来一个" follows a joke as
        # naturally as a song. When the built-in assistant has started to play
        # something for it, answering would pause that. Titles are full of
        # question words, and a request for music may be put as a question.
        engine, speaker, llm, store = self.engine(continuous=False)
        left_alone = (
            """小猪佩奇第三季 周杰伦 晴天 下一个故事 再来一个 换一个 下一个 继续
            来点说唱 说好不哭 讲不出再见 讲真的 告白气球 听妈妈的话 读你 背对背拥抱
            写给黄淮 海底小纵队 我要睡觉了 换个故事 来点好听的 十万个为什么 爸爸去哪儿
            你怎么舍得我难过 有没有人告诉你 每日推荐 有什么好听的歌
            读书郎 说唱 推荐几首好听的歌 读唐诗""".split()
        )
        left_alone += ["What a wonderful world", "How far I'll go", "Tell me why"]
        for text in left_alone:
            with self.subTest(text, plays=True):
                self.assertEqual(
                    await self.routed(engine, store, text, True), ROUTE_NATIVE
                )
        self.assertEqual(llm.requests, [])
        self.assertEqual(speaker.events, [])
        # Without that, the wording decides: none of these is a command.
        for text in left_alone:
            with self.subTest(text, plays=False):
                self.assertEqual(await self.routed(engine, store, text), ROUTE_MODEL)
                engine._more_until = 0.0  # each one on its own
        # A request to tell, explain or write something is for the model
        # whatever the speaker played: the built-in assistant answers "讲个故事"
        # with a recording.
        for_the_model = (
            """讲个故事 给我讲个睡前故事 讲一个关于恐龙的故事 再讲一个 说个笑话
            讲讲三国 说说你的看法 念首诗 背一首古诗 帮我写一首诗 写一首关于春天的诗
            告诉我一个冷知识 解释一下相对论 翻译一下你好 请给我讲个故事 你再讲一个
            讲故事 给我讲故事 讲笑话 背古诗 念唐诗 讲睡前故事 推荐一本书""".split()
        )
        for_the_model += ["tell me a story", "Explain black holes"]
        for text in for_the_model:
            with self.subTest(text, plays=True):
                engine._more_until = 0.0
                self.assertEqual(
                    await self.routed(engine, store, text, True), ROUTE_MODEL
                )
        self.assertEqual(len(llm.requests), len(left_alone) + len(for_the_model))

    async def test_another_one_follows_what_the_model_has_just_told(self):
        # A child asks for a poem and the model recites one. "再来一首" asks
        # for another poem, although the same words skip a song while music
        # plays, and although the built-in assistant may take them for that.
        engine, speaker, llm, store = self.engine(continuous=False)

        async def routed(text, plays=False):
            return await self.routed(engine, store, text, plays)

        more = (
            "再来一首 下一首 换一首 上一首 再来一个 下一个 换一个 继续 再背一首".split()
        )
        more += "再来一曲 换首别的 再讲一个 然后呢 再来一首。 换一首，".split()
        self.assertEqual(await routed("背一首古诗"), ROUTE_MODEL)
        for text in more:
            for plays in (False, True):
                with self.subTest(text, plays=plays):
                    self.assertEqual(await routed(text, plays), ROUTE_MODEL)
        self.assertEqual(len(llm.requests), 1 + 2 * len(more))
        # What is plainly the speaker's stays the speaker's, and ends this.
        for text in ("下一集", "跳过", "重播", "大一点"):
            self.assertEqual(await routed("背一首古诗"), ROUTE_MODEL)
            with self.subTest(text, after="a poem"):
                self.assertEqual(await routed(text), ROUTE_NATIVE)
        for text in ("再来一首", "下一首", "换一首"):
            with self.subTest(text, after="a command to the speaker"):
                self.assertEqual(await routed(text, True), ROUTE_NATIVE)
        # A title the speaker plays is no follow-up, however soon it comes.
        self.assertEqual(await routed("讲个笑话"), ROUTE_MODEL)
        for _ in range(3):
            self.assertEqual(await routed("小猪佩奇", True), ROUTE_NATIVE)
        # After an ordinary question there is nothing to have more of.
        self.assertEqual(await routed("今天星期几"), ROUTE_MODEL)
        self.assertEqual(await routed("下一首"), ROUTE_NATIVE)
        self.assertEqual(await routed("今天星期几"), ROUTE_MODEL)
        self.assertEqual(await routed("再来一个", True), ROUTE_NATIVE)
        self.assertEqual(await routed("再来一个"), ROUTE_MODEL)  # by its wording
        # Nor after an apology: nothing was told.
        llm.replies.append(LLMError("down"))
        self.assertEqual(await routed("背一首古诗"), ROUTE_MODEL)
        self.assertEqual(await routed("再来一首"), ROUTE_NATIVE)
        # And not for ever.
        self.assertEqual(await routed("背一首古诗"), ROUTE_MODEL)
        with patch("xiaobrain.engine.FOLLOW_UP_SECONDS", 0.0):
            self.assertEqual(await routed("背一首古诗"), ROUTE_MODEL)
            self.assertEqual(await routed("再来一首"), ROUTE_NATIVE)
        # While the story is still being told, "换一个" is about the story.
        llm.delay = 0.3
        await engine.handle(Utterance("讲个长故事", now_ms(), ""))
        await asyncio.sleep(0.05)
        self.assertEqual(await routed("换一个", True), ROUTE_MODEL)
        llm.delay = 0.0
        # In keyword mode only what was addressed to the model.
        keyword, _, _, kept = self.engine(continuous=False, mode="keyword")
        self.assertEqual(await self.routed(keyword, kept, "请背一首古诗"), ROUTE_MODEL)
        self.assertEqual(await self.routed(keyword, kept, "再来一首"), ROUTE_NATIVE)
        self.assertEqual(await self.routed(keyword, kept, "请再来一个"), ROUTE_MODEL)
        for text in ("请再来一首", "请下一首", "帮我换一首"):
            await self.routed(keyword, kept, "请背一首古诗")
            with self.subTest(text, mode="keyword"):
                self.assertEqual(await self.routed(keyword, kept, text), ROUTE_MODEL)

    async def test_only_a_piece_is_followed_by_another(self):
        # A sum, a translation or an opinion is no story: "下一首" said after
        # one, over music, has to skip the song.
        engine, _, _, store = self.engine(continuous=False)
        for text in (
            "告诉我三加五等于几",
            "帮我算一下三十五加六十七",
            "帮我翻译一下苹果",
            "解释一下什么是光合作用",
            "这首诗是什么意思",
            "说说你的看法",
            "你会讲笑话吗",
        ):
            with self.subTest(text):
                self.assertEqual(await self.routed(engine, store, text), ROUTE_MODEL)
                self.assertEqual(
                    await self.routed(engine, store, "下一首", True), ROUTE_NATIVE
                )
        for text in ("背一下静夜思", "给我们讲个故事", "来首诗", "tell me a joke"):
            with self.subTest(text):
                self.assertEqual(await self.routed(engine, store, text), ROUTE_MODEL)
                self.assertEqual(
                    await self.routed(engine, store, "下一首"), ROUTE_MODEL
                )
        # Named pieces are the model's also when the speaker plays a recording.
        for text in (
            "来个笑话",
            "我想听个笑话",
            "来个谜语",
            "给宝宝讲个故事",
            "再来一个笑话",
            "换个笑话",
        ):
            with self.subTest(text, plays=True):
                self.assertEqual(
                    await self.routed(engine, store, text, True), ROUTE_MODEL
                )

    def test_marks_after_the_wake_word_or_a_keyword(self):
        every, _, _, _ = self.engine()
        for text in ("小爱同学！关灯", "小爱同学、关灯", "小爱同学……关灯"):
            self.assertEqual(every.route(text), (ROUTE_NATIVE, "关灯"), text)
        keyword, _, _, _ = self.engine(mode="keyword", keywords=["请", "帮我"])
        for text in ("请。", "请？", "帮我……"):
            self.assertEqual(keyword.route(text)[0], ROUTE_IGNORE, text)
        self.assertEqual(keyword.route("请！关灯")[0], ROUTE_NATIVE)
        self.assertEqual(keyword.route("请。今天星期几"), (ROUTE_MODEL, "今天星期几"))

    async def test_the_signal_can_be_switched_off(self):
        # It rests on how the history records what the speaker did, which has
        # not been seen on every model of speaker.
        engine, speaker, llm, store = self.engine(continuous=False)
        with self.assertLogs("xiaobrain.engine", "INFO") as logged:
            await engine.handle(Utterance("晴天", now_ms(), "好的", native_action=True))
        self.assertIn("-> native (the speaker has started to play", logged.output[0])
        engine.settings.native_actions = False
        await engine.handle(Utterance("晴天", now_ms(), "好的", native_action=True))
        await engine.idle()
        self.assertEqual(
            [u["route"] for u in store.recent_utterances(2)],
            [ROUTE_NATIVE, ROUTE_MODEL],
        )

    async def test_a_question_stopped_before_its_answer_is_not_asked_again(self):
        # "给我讲个很长的故事", and before the first word "停" (or a command to a
        # device). Minutes later another question must not bring the story back.
        engine, speaker, llm, store = self.engine(continuous=False)
        for number, stop in enumerate(("停", "别说了", "暂停", "打开客厅的灯")):
            with self.subTest(stop):
                llm.delay = 0.2
                story = f"给我讲个很长的故事，第{number}个"
                await engine.handle(Utterance(story, now_ms(), ""))
                await asyncio.sleep(0.05)
                await engine.handle(Utterance(stop, now_ms(), "好的"))
                await engine.idle()
                self.assertEqual(speaker.said, [])
                llm.delay = 0.0
                await engine.handle(Utterance("现在几点了", now_ms(), ""))
                await engine.idle()
                _, messages = llm.requests[-1]
                self.assertNotIn("故事", "".join(m.text for m in messages))
                asked = [t for t in store.recent_turns(100) if t.text == story]
                self.assertEqual([t.meta.get("set_aside") for t in asked], [True])
                self.assertEqual(engine.brain._answering, {})
                speaker.events.clear()
        # It stays part of what memory is made from.
        await engine.brain.distill(force=True)
        self.assertIn("给我讲个很长的故事，第0个", llm.extractions[-1][1])
        # Stopped by another question, it is still open and goes along.
        llm.delay = 0.2
        await engine.handle(Utterance("记住我明天上午要去看牙医", now_ms(), ""))
        await asyncio.sleep(0.05)
        llm.delay = 0.0
        await engine.handle(Utterance("后天呢", now_ms(), ""))
        await engine.idle()
        self.assertIn("看牙医", llm.requests[-1][1][-1].text)

    def test_an_end_mark_does_not_change_who_it_is_for(self):
        engine, _, _, _ = self.engine()
        for text in (
            "下一首。",
            "暂停。",
            "关灯。",
            "再大一点。",
            "灯关了吗？",
            "播放音乐！",
        ):
            with self.subTest(text):
                self.assertEqual(engine.route(text), (ROUTE_NATIVE, text))
        for text in ("今天星期几？", "给我讲个笑话。"):
            with self.subTest(text):
                self.assertEqual(engine.route(text), (ROUTE_MODEL, text))

    async def test_two_questions_in_one_look_are_both_part_of_the_conversation(self):
        # After a slow poll two utterances arrive together. The first answer
        # is cancelled at once, but its question was asked: it goes along with
        # the second, and into memory.
        engine, speaker, llm, store = self.engine(continuous=False)
        await engine.handle(Utterance("记住我明天上午要去看牙医", now_ms()))
        await engine.handle(Utterance("现在几点了", now_ms()))
        await engine.idle()
        self.assertEqual(
            [turn.text for turn in store.recent_turns() if turn.role == "user"],
            ["记住我明天上午要去看牙医", "现在几点了"],
        )
        _, messages = llm.requests[-1]
        self.assertIn("看牙医", messages[-1].text)
        self.assertIn("现在几点了", messages[-1].text)
        # One answer, and no conversation left marked as in use.
        self.assertEqual(speaker.said, ["好的。"])
        self.assertEqual(engine.brain._answering, {})

    def test_routing_is_quick_whatever_is_said(self):
        engine, _, _, _ = self.engine()
        for text in ("把" * 2000, "放" + "啊" * 2000, "turn the " + "a " * 1000):
            with self.subTest(text[:8]):
                start = time.perf_counter()
                engine.route(text)
                self.assertLess(time.perf_counter() - start, 0.5)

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
        self.assertEqual(engine.status()["last_error"], "no network")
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
        # The reason for an apology stays readable after things work again,
        # with the time it happened.
        status = engine.status()
        self.assertEqual(status["last_error"], "no network")
        self.assertAlmostEqual(status["last_error_at_ms"], now_ms(), delta=5000)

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

    async def test_a_refusal_nobody_waited_for_still_counts(self):
        # The stream had already ended in a refusal while the first sentence
        # was being spoken, and then the person talked over it. The engine
        # never read the refusal, but the question must not be sent again.
        engine, speaker, llm, store = self.engine(continuous=False)
        speaker.say_seconds = 0.2
        original = llm.stream

        async def declined_after_a_sentence(system, messages):
            llm.requests.append((system, messages))
            yield "让我想想。"
            raise LLMRefused("declined mid-answer")

        llm.stream = declined_after_a_sentence
        await self.run_engine(engine)
        speaker.hear("一个中途被拒绝的问题")
        await asyncio.sleep(0.05)  # speaking; the refusal waits in the outbox
        llm.stream = original
        speaker.say_seconds = 0.0
        speaker.hear("算了，今天星期几")
        await self.settle(engine, speaker)
        self.assertEqual(speaker.said, ["让我想想。", "好的。"])
        _, messages = llm.requests[-1]
        self.assertEqual([m.role for m in messages], ["user"])
        self.assertNotIn("被拒绝", messages[0].text)
        turns = store.recent_turns()
        self.assertEqual(
            [t.meta.get("unanswered") for t in turns],
            ["refused", "refused", None, None],
        )

    async def test_a_reply_with_nothing_to_say_is_a_failure(self):
        # Only a link: the built-in answer was silenced, and reading the reply
        # aloud would say nothing. Silence must not pass for an answer.
        engine, speaker, llm, store = self.engine()
        llm.replies = [
            "https://www.mi.com/service",
            "好的。\nhttps://www.mi.com\n就是这个。",
        ]
        await self.run_engine(engine)
        speaker.hear("小米客服的网址是什么")
        await self.settle(engine, speaker)
        self.assertEqual(speaker.said, ["抱歉，我现在联系不上Claude，请稍后再试。"])
        self.assertEqual(engine.status()["answered"], 0)
        self.assertEqual(store.recent_turns()[0].meta["unanswered"], "failed")
        # A link among words is simply left out by the speaker.
        speaker.hear("再说一遍")
        await self.settle(engine, speaker)
        self.assertEqual(engine.status()["answered"], 1)
        self.assertEqual(len(speaker.said), 2)
        self.assertEqual(store.recent_turns()[-1].meta["interrupted"], False)

    async def test_stopping_in_mid_answer_leaves_nothing_running(self):
        engine, speaker, llm, store = self.engine()
        speaker.say_seconds = 30
        llm.replies = ["这是一个很长的故事。" * 20]
        before = asyncio.all_tasks()
        task = asyncio.create_task(engine.run())
        speaker.hear("讲个长故事")
        while not speaker.said:
            await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        self.assertTrue(task.cancelled())
        # Memory maintenance and the answer are both over: the caller closes
        # the store and the model client next.
        left = [t for t in asyncio.all_tasks() - before if not t.done()]
        self.assertEqual(left, [])
        self.assertEqual(engine.status()["state"], "stopped")
        # What was being said when the service stopped is in the log.
        turns = store.recent_turns()
        self.assertEqual([t.role for t in turns], ["user", "assistant"])
        self.assertTrue(turns[1].meta["interrupted"])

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
