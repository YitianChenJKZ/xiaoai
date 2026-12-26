"""Both model backends, driven through the real SDKs against local fake servers.

Nothing here reaches the internet. The fakes listen on 127.0.0.1, every backend
is given their address and a dummy key explicitly, and each test runs without
the provider and proxy variables of whoever started the test run.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
import unittest
from typing import Any
from unittest import mock

import aiohttp
import anthropic
import httpx2
import openai
from pydantic import BaseModel, TypeAdapter

from fakes.llm import FakeAnthropic, FakeLLMServer, FakeOpenAI
from xiaobrain.brain import Brain
from xiaobrain.config import Settings
from xiaobrain.llm import get_llm
from xiaobrain.llm.base import LLM, ChatMessage, LLMError, LLMRefused, SystemBlock
from xiaobrain.llm.claude import FALLBACK_MODELS, ClaudeLLM
from xiaobrain.llm.openai import EXTRACT_MAX_OUTPUT_TOKENS, OpenAILLM
from xiaobrain.llm.openai import _translate as translate_openai_error
from xiaobrain.store import Store

SYSTEM = [
    SystemBlock("You are a voice assistant at home.", cache=True),
    SystemBlock("<memory>\n- 小明喜欢喝茶\n</memory>", cache=True),
    SystemBlock("The front door sensor reports: closed."),
]
MESSAGES = [
    ChatMessage("user", "[2026-12-25 09:00 Friday] 你好"),
    ChatMessage("assistant", "你好！有什么可以帮你？"),
    ChatMessage("user", "[2026-12-25 09:01 Friday] 今天天气怎么样？"),
]
EPHEMERAL = {"type": "ephemeral"}
#: Tells either SDK not to retry, so a 429 or 500 does not sit through backoff.
NO_RETRY = {"x-should-retry": "false"}
TIME_TAG = re.compile(r"^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2} \w+\] ")

_AMBIENT = re.compile(r"^(ANTHROPIC|OPENAI)_|^(ALL|HTTPS?|NO)_PROXY$", re.IGNORECASE)


#: Bodies that claim to be JSON and are not: what a gateway sends when it
#: answers every address with its own page, or cuts a reply short.
NOT_JSON_AFTER_ALL: dict[str, Any] = {
    f"called json: {name}": {"raw": body, "content_type": "application/json"}
    for name, body in {
        "nothing": "",
        "a page": "<html><body>Please sign in</body></html>",
        "cut off": '{"id": "msg_1", "type": "message", "content": [{"type": "te',
        "not utf-8": "登录".encode("utf-16-le"),
    }.items()
}


class Reminder(BaseModel):
    """A small schema for the structured-output tests."""

    title: str
    minutes: int
    tags: list[str]


REMINDER = Reminder(title="买牛奶", minutes=30, tags=["购物"])
REMINDER_JSON = REMINDER.model_dump_json()


def offline_environment() -> dict[str, str]:
    """The environment without what a provider SDK reads, and with proxies off.

    ``NO_PROXY=*`` makes the SDKs' HTTP client ignore every proxy setting,
    including the system-wide ones macOS and Windows would fall back on.
    """
    kept = {key: value for key, value in os.environ.items() if not _AMBIENT.search(key)}
    return {**kept, "NO_PROXY": "*"}


async def collect(llm: LLM) -> list[str]:
    return [piece async for piece in llm.stream(SYSTEM, MESSAGES)]


class OfflineCase(unittest.IsolatedAsyncioTestCase):
    """A scratch directory, and an environment that cannot steer an SDK away."""

    def setUp(self) -> None:
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = scratch.name
        environment = mock.patch.dict(os.environ, offline_environment(), clear=True)
        environment.start()
        self.addCleanup(environment.stop)

    async def asyncSetUp(self) -> None:
        # The SDKs build their response parsers on first use, which holds the
        # loop for a few tenths of a second, once per process. asyncio's debug
        # mode would report that as a slow callback in whichever test is first.
        asyncio.get_running_loop().slow_callback_duration = 2.0


class BackendCase(OfflineCase):
    """One fake provider per test, and a backend that talks to nothing else."""

    fake_class: type[FakeLLMServer]
    provider = ""
    model = ""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.fake = self.fake_class()
        await self.fake.start()
        self.addAsyncCleanup(self.fake.stop)

    def settings(self, **overrides: Any) -> Settings:
        values: dict[str, Any] = {
            "provider": self.provider,
            "model": self.model,
            "api_key": "test-key",
            "api_base": self.fake.base_url,
            "data_dir": self.scratch,
        }
        return Settings(**{**values, **overrides})

    def backend(self, **overrides: Any) -> LLM:
        llm = get_llm(self.settings(**overrides))
        self.addAsyncCleanup(llm.close)
        return llm

    async def failing_stream(
        self, llm: LLM, expected: type[LLMError] = LLMError
    ) -> tuple[list[str], LLMError]:
        """The pieces a stream yields before it fails, and the failure."""
        pieces: list[str] = []
        with self.assertRaises(expected) as caught:
            async for piece in llm.stream(SYSTEM, MESSAGES):
                pieces.append(piece)
        return pieces, caught.exception

    def assert_plain_error(self, error: LLMError, cause: type[BaseException]) -> None:
        """A failure of the service, not a refusal, that kept the SDK's reason."""
        self.assertNotIsInstance(error, LLMRefused)
        self.assertIsInstance(error.__cause__, cause)


class StoppingEarly:
    """For both backends: an answer that nobody waits for any longer."""

    async def test_stopping_early_leaves_the_backend_usable(self):
        slow = {"text": "一二三四五六七八九十" * 20, "delay": 0.01}
        llm = self.backend()

        with self.subTest("the stream is closed"):
            self.fake.reply = slow
            stream = llm.stream(SYSTEM, MESSAGES)
            self.assertEqual(await anext(stream), "一二三四")
            await stream.aclose()
            self.fake.reply = "好的。"
            self.assertEqual("".join(await collect(llm)), "好的。")

        # What the engine does when someone talks over an answer.
        with self.subTest("the task reading it is cancelled"):
            self.fake.reply = slow
            started = asyncio.Event()

            async def listen() -> None:
                async for _ in llm.stream(SYSTEM, MESSAGES):
                    started.set()

            task = asyncio.create_task(listen())
            await asyncio.wait_for(started.wait(), timeout=5)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.fake.reply = "好的。"
            self.assertEqual("".join(await collect(llm)), "好的。")


class ClaudeTests(StoppingEarly, BackendCase):
    fake_class = FakeAnthropic
    provider = "claude"

    async def test_stream_yields_the_reply_and_sends_the_expected_request(self):
        text = "今天晴，最高二十度。Have a nice day!"
        self.fake.reply = text
        llm = self.backend(max_tokens=1234)
        self.assertIsInstance(llm, ClaudeLLM)
        self.assertEqual((llm.provider, llm.model), ("claude", "claude-opus-5-6"))

        pieces = await collect(llm)

        self.assertEqual("".join(pieces), text)
        self.assertGreater(len(pieces), 1)
        self.assertEqual(len(self.fake.requests), 1)
        headers, body = self.fake.requests[0]
        self.assertEqual(body["model"], "claude-opus-5-6")
        self.assertEqual(body["max_tokens"], 1234)
        self.assertIs(body["stream"], True)
        self.assertEqual(
            body["system"],
            [
                {"type": "text", "text": SYSTEM[0].text, "cache_control": EPHEMERAL},
                {"type": "text", "text": SYSTEM[1].text, "cache_control": EPHEMERAL},
                {"type": "text", "text": SYSTEM[2].text},
            ],
        )
        self.assertEqual(body["cache_control"], EPHEMERAL)
        self.assertEqual(body["output_config"]["effort"], "low")
        self.assertEqual(
            body["messages"], [{"role": m.role, "content": m.text} for m in MESSAGES]
        )
        self.assertEqual(
            [m["role"] for m in body["messages"]], ["user", "assistant", "user"]
        )
        self.assertEqual(body["fallbacks"], "default")
        self.assertIn("server-side-fallback-2026-07-01", headers["anthropic-beta"])

    async def test_no_fallback_when_switched_off_or_unsupported_by_the_model(self):
        self.assertNotIn("claude-haiku-5-5", FALLBACK_MODELS)
        # The provider's list of models with server-side fallback.
        self.assertEqual(
            sorted(FALLBACK_MODELS),
            sorted(
                "claude-fable-5-2 claude-mythos-5-2 claude-fable-5-1 claude-mythos-5-1 "
                "claude-fable-5 claude-opus-5-6 claude-opus-5-5 claude-opus-5 "
                "claude-sonnet-5-6 claude-sonnet-5-5".split()
            ),
        )
        for overrides in ({"fallbacks": False}, {"model": "claude-haiku-5-5"}):
            with self.subTest(**overrides):
                await collect(self.backend(**overrides))
                headers, body = self.fake.requests[-1]
                self.assertNotIn("fallbacks", body)
                self.assertNotIn(
                    "server-side-fallback", headers.get("anthropic-beta", "")
                )
                # Everything else about the request stays as it was.
                self.assertEqual(body["cache_control"], EPHEMERAL)
                self.assertEqual(body["output_config"]["effort"], "low")
                self.assertIs(body["stream"], True)

    async def test_effort_can_be_left_to_the_api_default(self):
        await collect(self.backend(effort=""))
        self.assertNotIn("output_config", self.fake.requests[0].body)

    async def test_explicit_settings_win_over_the_environment(self):
        ambient = {
            "ANTHROPIC_API_KEY": "ambient-key",
            "ANTHROPIC_AUTH_TOKEN": "ambient-token",
            "ANTHROPIC_BASE_URL": "http://127.0.0.1:9",
        }
        with mock.patch.dict(os.environ, ambient):
            pieces = await collect(self.backend())
        self.assertEqual("".join(pieces), f"echo: {MESSAGES[-1].text}")
        headers = self.fake.requests[0].headers
        # Older SDKs sent the key as x-api-key, this one as a bearer token.
        sent = headers.get("x-api-key", "") + headers.get("authorization", "")
        self.assertIn("test-key", sent)
        self.assertNotIn("ambient", sent)

    async def test_missing_credentials_are_reported_when_the_backend_is_built(self):
        home = os.path.join(self.scratch, "home")
        os.mkdir(home)
        nowhere = {"HOME": home, "USERPROFILE": home, "APPDATA": home}
        with self.subTest("no key and no login profile"):
            with mock.patch.dict(os.environ, nowhere):
                with self.assertRaises(LLMError) as caught:
                    get_llm(self.settings(api_key=""))
            self.assertIn("ANTHROPIC_API_KEY", str(caught.exception))
        with self.subTest("a profile directory without a profile"):
            with mock.patch.dict(os.environ, {"ANTHROPIC_CONFIG_DIR": home}):
                with self.assertRaises(LLMError):
                    get_llm(self.settings(api_key=""))
        self.assertEqual(self.fake.requests, [])

    async def test_refusal_raises_after_the_text_so_far(self):
        details = {"type": "refusal", "category": "cyber", "explanation": "No."}
        llm = self.backend()
        for text in ("让我想想。", ""):
            with self.subTest(text=text):
                self.fake.reply = {
                    "text": text,
                    "stop_reason": "refusal",
                    "stop_details": details,
                }
                pieces, error = await self.failing_stream(llm, LLMRefused)
                self.assertEqual("".join(pieces), text)
                self.assertIn("cyber", str(error))

    async def test_rejected_key_is_reported_as_a_key_problem(self):
        self.fake.reply = {
            "status": 401,
            "error": {"type": "authentication_error", "message": "invalid x-api-key"},
        }
        pieces, error = await self.failing_stream(self.backend())
        self.assertEqual(pieces, [])
        self.assert_plain_error(error, anthropic.AuthenticationError)
        self.assertRegex(str(error), r"(?i)\bkey\b")
        self.assertEqual(len(self.fake.requests), 1)

    async def test_api_failures_become_llm_errors(self):
        cases: dict[str, tuple[dict[str, Any], type[BaseException]]] = {
            "permission": ({"status": 403}, anthropic.PermissionDeniedError),
            "bad request": ({"status": 400}, anthropic.BadRequestError),
            "rate limit": (
                {"status": 429, "headers": NO_RETRY},
                anthropic.RateLimitError,
            ),
            "server error": (
                {"status": 500, "headers": NO_RETRY},
                anthropic.InternalServerError,
            ),
            "error in mid-stream": (
                {"text": "你好", "stream_error": {"type": "overloaded_error"}},
                anthropic.APIStatusError,
            ),
            "connection lost": (
                {"text": "你好", "disconnect": True},
                anthropic.APIConnectionError,
            ),
        }
        llm = self.backend()
        for name, (reply, cause) in cases.items():
            with self.subTest(name):
                self.fake.reply = reply
                before = len(self.fake.requests)
                pieces, error = await self.failing_stream(llm)
                self.assert_plain_error(error, cause)
                self.assertEqual("".join(pieces), reply.get("text", ""))
                self.assertEqual(len(self.fake.requests), before + 1)

    async def test_wrong_api_base_is_reported_as_not_found(self):
        llm = self.backend(api_base=f"{self.fake.base_url}/elsewhere")
        _, error = await self.failing_stream(llm)
        self.assert_plain_error(error, anthropic.NotFoundError)
        self.assertEqual(self.fake.requests, [])

    async def test_last_usage_reports_the_serving_model_and_cache_use(self):
        self.fake.reply = {
            "text": "好的。",
            "model": "claude-sonnet-5-6",
            "usage": {
                "input_tokens": 12,
                "output_tokens": 34,
                "cache_read_input_tokens": 5600,
                "cache_creation_input_tokens": 78,
            },
        }
        llm = self.backend()
        self.assertEqual(llm.last_usage, {})
        await collect(llm)
        usage = llm.last_usage
        self.assertEqual(usage["served_by"], "claude-sonnet-5-6")
        self.assertEqual(usage["input_tokens"], 12)
        # The stream opens with a provisional count; the final one must win.
        self.assertEqual(usage["output_tokens"], 34)
        self.assertEqual(usage["cache_read_input_tokens"], 5600)
        self.assertEqual(usage["cache_creation_input_tokens"], 78)

    async def test_extract_returns_a_validated_instance(self):
        self.fake.reply = REMINDER_JSON
        llm = self.backend()

        result = await llm.extract("Extract the reminder.", "半小时后买牛奶", Reminder)

        self.assertIsInstance(result, Reminder)
        self.assertEqual(result, REMINDER)
        self.assertEqual(llm.last_usage["served_by"], "claude-opus-5-6")
        self.assertEqual(len(self.fake.requests), 1)
        body = self.fake.requests[0].body
        self.assertFalse(body.get("stream"))
        self.assertEqual(body["model"], "claude-opus-5-6")
        self.assertEqual(body["system"], "Extract the reminder.")
        self.assertEqual(
            body["messages"], [{"role": "user", "content": "半小时后买牛奶"}]
        )
        output_format = body["output_config"]["format"]
        self.assertEqual(output_format["type"], "json_schema")
        self.assertEqual(
            set(output_format["schema"]["properties"]), {"title", "minutes", "tags"}
        )
        self.assertEqual(body["output_config"]["effort"], "low")

    async def test_extract_uses_the_memory_model_when_set(self):
        self.fake.reply = REMINDER_JSON
        llm = self.backend(memory_model="claude-haiku-5-5")
        await llm.extract("Extract the reminder.", "半小时后买牛奶", Reminder)
        headers, body = self.fake.requests[-1]
        self.assertEqual(body["model"], "claude-haiku-5-5")
        # That model takes no server-side fallback, so none is asked for.
        self.assertNotIn("fallbacks", body)
        self.assertNotIn("server-side-fallback", headers.get("anthropic-beta", ""))
        await collect(llm)
        self.assertEqual(self.fake.requests[-1].body["model"], "claude-opus-5-6")

    async def test_extract_has_a_fallback_of_its_own(self):
        # Memory distillation is background work; without a fallback, a
        # conversation the first model declines to read never becomes memory.
        handover = {
            "type": "fallback",
            "from": {"model": "claude-opus-5-6"},
            "to": {"model": "claude-opus-4-8"},
            "trigger": {"type": "refusal", "category": None},
        }
        self.fake.reply = {
            "model": "claude-opus-4-8",
            "content": [handover, {"type": "text", "text": REMINDER_JSON}],
        }
        llm = self.backend()
        result = await llm.extract("Extract the reminder.", "半小时后买牛奶", Reminder)
        self.assertEqual(result, REMINDER)
        self.assertEqual(llm.last_usage["served_by"], "claude-opus-4-8")
        headers, body = self.fake.requests[-1]
        self.assertEqual(body["fallbacks"], "default")
        self.assertIn("server-side-fallback-2026-07-01", headers["anthropic-beta"])
        self.assertEqual(body["output_config"]["format"]["type"], "json_schema")
        # A dated name of a model on the list counts as that model.
        await self.backend(memory_model="claude-sonnet-5-6-20260901").extract(
            "Extract the reminder.", "半小时后买牛奶", Reminder
        )
        self.assertEqual(self.fake.requests[-1].body["fallbacks"], "default")

    async def test_a_fallback_model_continues_the_same_reply(self):
        # The documented stream for a request declined part way through: the
        # open block closes, a `fallback` block arrives without deltas, and
        # the fallback model continues from the text already sent. Nothing is
        # withdrawn, so the reply is all of the text, in order.
        def text(index: int, words: str) -> list[tuple[str, dict]]:
            start = {"type": "text", "text": ""}
            delta = {"type": "text_delta", "text": words}
            return [
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": index,
                        "content_block": start,
                    },
                ),
                (
                    "content_block_delta",
                    {"type": "content_block_delta", "index": index, "delta": delta},
                ),
                ("content_block_stop", {"type": "content_block_stop", "index": index}),
            ]

        usage = {
            "input_tokens": 10,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens": 1,
        }
        message = {
            "id": "msg_fake_handover",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-6",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": usage,
        }
        handover = {
            "type": "fallback",
            "from": {"model": "claude-opus-5-6"},
            "to": {"model": "claude-opus-4-8"},
            "trigger": {"type": "refusal", "category": "cyber"},
        }

        def events(stop_reason: str) -> list[tuple[str, dict]]:
            stop = {"stop_reason": stop_reason, "stop_sequence": None}
            if stop_reason == "refusal":
                stop["stop_details"] = {"type": "refusal", "category": "cyber"}
            return [
                ("message_start", {"type": "message_start", "message": message}),
                *text(0, "先检查每一次写入缓冲区的长度，"),
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": 1,
                        "content_block": handover,
                    },
                ),
                ("content_block_stop", {"type": "content_block_stop", "index": 1}),
                *text(2, "再换用更安全的函数。"),
                (
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": stop,
                        "usage": {**usage, "output_tokens": 30},
                    },
                ),
                ("message_stop", {"type": "message_stop"}),
            ]

        llm = self.backend()
        self.fake.reply = {"events": events("end_turn")}
        self.assertEqual(
            "".join(await collect(llm)),
            "先检查每一次写入缓冲区的长度，再换用更安全的函数。",
        )
        # The message still names the model that began; the log should name
        # the one that finished.
        self.assertEqual(llm.last_usage["served_by"], "claude-opus-4-8")
        self.assertEqual(llm.last_usage["output_tokens"], 30)
        # Every model may still decline: then nobody answered.
        self.fake.reply = {"events": events("refusal")}
        pieces, error = await self.failing_stream(llm, LLMRefused)
        self.assertIn("cyber", str(error))

    async def test_a_server_that_is_not_the_api_is_named_as_such(self):
        # A proxy's sign-in page, or an address that serves something else.
        replies: dict[str, Any] = {
            "web page": {"raw": "<html><body>Please sign in</body></html>"},
            "empty": {"raw": ""},
            "other json": {"raw": '{"ok": true}', "content_type": "application/json"},
            "a list": {"raw": "[1, 2]", "content_type": "application/json"},
            "broken events": {
                "raw": "event: message_start\ndata: {not json\n\n",
                "content_type": "text/event-stream",
            },
            **NOT_JSON_AFTER_ALL,
        }
        llm = self.backend()
        for name, reply in replies.items():
            self.fake.reply = reply
            for label, call in (
                ("stream", lambda: collect(llm)),
                ("extract", lambda: llm.extract("Extract.", "…", Reminder)),
            ):
                with (
                    self.subTest(name, call=label),
                    # The traceback is for `--verbose`; the error stays one line.
                    self.assertNoLogs("xiaobrain.llm", "INFO"),
                    self.assertLogs("xiaobrain.llm", "DEBUG"),
                ):
                    with self.assertRaises(LLMError) as caught:
                        await call()
                    self.assertNotIsInstance(caught.exception, LLMRefused)
                    self.assertIn(
                        "did not answer like the Claude API", str(caught.exception)
                    )
                    self.assertIn("api_base", str(caught.exception))

    async def test_extract_rejects_unusable_output(self):
        refusal = {"type": "refusal", "category": "cyber"}
        cases: dict[str, Any] = {
            "cut off": {"text": REMINDER_JSON[:12], "stop_reason": "max_tokens"},
            "complete but cut off": {
                "text": REMINDER_JSON,
                "stop_reason": "max_tokens",
            },
            "not json": "Sure! Here is the reminder you asked for.",
            "wrong shape": json.dumps({"title": "买牛奶"}),
            "nothing": "",
            "refused": {"stop_reason": "refusal", "stop_details": refusal},
        }
        llm = self.backend()
        for name, reply in cases.items():
            with self.subTest(name):
                self.fake.reply = reply
                with self.assertRaises(LLMError) as caught:
                    await llm.extract("Extract the reminder.", "…", Reminder)
                # One line, whatever the validator had to say.
                self.assertNotIn("\n", str(caught.exception))
        self.fake.reply = json.dumps({"title": "买牛奶"})
        with self.assertRaises(LLMError) as caught:
            await llm.extract("Extract the reminder.", "…", Reminder)
        self.assertRegex(str(caught.exception), "unusable structured output: minutes")

    async def test_extract_tells_a_refusal_from_bad_output(self):
        # Declined part way through its JSON: half a document is left. That
        # is a refusal, with or without a fallback in the request.
        refusal = {"type": "refusal", "category": "cyber"}
        self.fake.reply = {
            "text": REMINDER_JSON[:15],
            "stop_reason": "refusal",
            "stop_details": refusal,
        }
        for overrides in (
            {},
            {"memory_model": "claude-haiku-5-5"},
            {"fallbacks": False},
        ):
            with self.subTest(**overrides), self.assertRaises(LLMRefused) as caught:
                await self.backend(**overrides).extract("Extract.", "…", Reminder)
            self.assertIn("cyber", str(caught.exception))

    async def test_extract_names_a_json_reply_that_is_not_json(self):
        # A gateway that answers 200 and says JSON, with something else inside.
        llm = self.backend()
        for body in (
            "",
            "<html>Please sign in</html>",
            '{"content": [',
            "\ufffd\ufffd",
        ):
            self.fake.reply = {"raw": body, "content_type": "application/json"}
            with self.subTest(body=body), self.assertRaises(LLMError) as caught:
                await llm.extract("Extract the reminder.", "…", Reminder)
            self.assertIn("did not answer like the Claude API", str(caught.exception))
            self.assertIn("api_base", str(caught.exception))

    async def test_extract_reports_api_failures(self):
        self.fake.reply = {"status": 401}
        with self.assertRaises(LLMError) as caught:
            await self.backend().extract("Extract the reminder.", "…", Reminder)
        self.assert_plain_error(caught.exception, anthropic.AuthenticationError)
        self.assertRegex(str(caught.exception), r"(?i)\bkey\b")


class OpenAITests(StoppingEarly, BackendCase):
    fake_class = FakeOpenAI
    provider = "openai"
    model = "test-model"

    async def test_stream_yields_the_reply_and_sends_the_expected_request(self):
        text = "今天晴，最高二十度。Have a nice day!"
        self.fake.reply = text
        llm = self.backend(max_tokens=1234)
        self.assertIsInstance(llm, OpenAILLM)
        self.assertEqual((llm.provider, llm.model), ("openai", "test-model"))

        pieces = await collect(llm)

        self.assertEqual("".join(pieces), text)
        self.assertGreater(len(pieces), 1)
        self.assertEqual(len(self.fake.requests), 1)
        headers, body = self.fake.requests[0]
        self.assertEqual(headers["authorization"], "Bearer test-key")
        self.assertEqual(body["model"], "test-model")
        self.assertIs(body["stream"], True)
        self.assertEqual(
            body["instructions"],
            "You are a voice assistant at home.\n\n"
            "<memory>\n- 小明喜欢喝茶\n</memory>\n\n"
            "The front door sensor reports: closed.",
        )
        self.assertEqual(
            body["input"], [{"role": m.role, "content": m.text} for m in MESSAGES]
        )
        self.assertEqual(
            [item["role"] for item in body["input"]], ["user", "assistant", "user"]
        )
        self.assertIs(body["store"], False)
        self.assertEqual(body["max_output_tokens"], 1234)
        self.assertNotIn("reasoning", body)

    async def test_reasoning_effort_is_sent_only_when_set(self):
        self.fake.reply = lambda body, headers: (
            REMINDER_JSON if "text" in body else "想好了。"
        )
        for effort, expected in (("", None), ("high", {"effort": "high"})):
            with self.subTest(effort=effort):
                llm = self.backend(effort=effort)
                # With an effort the fake answers as a reasoning model does,
                # with a reasoning item ahead of the message.
                self.assertEqual("".join(await collect(llm)), "想好了。")
                self.assertEqual(self.fake.requests[-1].body.get("reasoning"), expected)
                self.assertEqual(await llm.extract("…", "…", Reminder), REMINDER)
                self.assertEqual(self.fake.requests[-1].body.get("reasoning"), expected)

    async def test_explicit_settings_win_over_the_environment(self):
        ambient = {
            "OPENAI_API_KEY": "ambient-key",
            "OPENAI_BASE_URL": "http://127.0.0.1:9/v1",
            "OPENAI_ORG_ID": "org-ambient",
            "OPENAI_PROJECT_ID": "proj-ambient",
        }
        with mock.patch.dict(os.environ, ambient):
            pieces = await collect(self.backend())
        self.assertEqual("".join(pieces), f"echo: {MESSAGES[-1].text}")
        headers = self.fake.requests[0].headers
        self.assertEqual(headers["authorization"], "Bearer test-key")

    async def test_missing_key_is_reported_when_the_backend_is_built(self):
        with self.assertRaises(LLMError) as caught:
            get_llm(self.settings(api_key=""))
        self.assertIn("OPENAI_API_KEY", str(caught.exception))
        self.assertEqual(self.fake.requests, [])

    async def test_refusal_raises_llm_refused_with_the_models_words(self):
        self.fake.reply = {"refusal": "I'm sorry, but I can't\nhelp with that."}
        llm = self.backend()
        pieces, error = await self.failing_stream(llm, LLMRefused)
        # The refusal is the reason, not something to read out as the answer.
        self.assertEqual(pieces, [])
        self.assertIn("I can't help with that.", str(error))
        self.assertEqual(llm.last_usage["served_by"], "test-model")

    async def test_requests_turned_down_for_their_content_are_refusals(self):
        flagged = {"code": "invalid_prompt", "message": "Your prompt was flagged."}
        cases: dict[str, tuple[dict[str, Any], str]] = {
            "filter cut the answer": (
                {"text": "第一步是", "incomplete": "content_filter"},
                "content filter",
            ),
            "request rejected": ({"status": 400, "error": flagged}, "flagged"),
            "response failed": ({"failed": flagged}, "flagged"),
        }
        llm = self.backend()
        for name, (reply, fragment) in cases.items():
            with self.subTest(name):
                self.fake.reply = reply
                pieces, error = await self.failing_stream(llm, LLMRefused)
                self.assertEqual("".join(pieces), reply.get("text", ""))
                self.assertIn(fragment, str(error))

    async def test_response_cut_off_by_the_token_budget_just_ends(self):
        self.fake.reply = {
            "text": "很久很久以前，有一个",
            "incomplete": "max_output_tokens",
            "usage": {"input_tokens": 40, "output_tokens": 1234},
        }
        llm = self.backend()
        self.assertEqual("".join(await collect(llm)), "很久很久以前，有一个")
        self.assertEqual(llm.last_usage["output_tokens"], 1234)

    async def test_budget_spent_before_any_text_is_an_error(self):
        # What a reasoning model does when thinking uses up the whole budget.
        self.fake.reply = {"incomplete": "max_output_tokens"}
        pieces, error = await self.failing_stream(self.backend(effort="high"))
        self.assertEqual(pieces, [])
        self.assertNotIsInstance(error, LLMRefused)
        self.assertIn("max_tokens", str(error))

    async def test_rejected_key_is_reported_as_a_key_problem(self):
        self.fake.reply = {
            "status": 401,
            "error": {"message": "Incorrect API key provided: test-key."},
        }
        pieces, error = await self.failing_stream(self.backend())
        self.assertEqual(pieces, [])
        self.assert_plain_error(error, openai.AuthenticationError)
        self.assertIn("OPENAI_API_KEY", str(error))
        self.assertEqual(len(self.fake.requests), 1)

    async def test_api_failures_become_one_line_llm_errors(self):
        quota = {"code": "insufficient_quota", "message": "You exceeded your quota."}
        cases: dict[str, tuple[dict[str, Any], type[BaseException], str]] = {
            "permission": (
                {"status": 403, "error": {"message": "Country not\nsupported."}},
                openai.PermissionDeniedError,
                "OpenAI denied access with this API key: Country not supported.",
            ),
            "bad request": (
                {"status": 400, "error": {"message": "Unsupported parameter."}},
                openai.BadRequestError,
                "OpenAI API error 400: Unsupported parameter.",
            ),
            "rate limit": (
                {"status": 429, "headers": NO_RETRY},
                openai.RateLimitError,
                "OpenAI is rate limiting this key; try again shortly.",
            ),
            "out of quota": (
                {"status": 429, "headers": NO_RETRY, "error": quota},
                openai.RateLimitError,
                "The OpenAI account has no quota left; check its plan and billing.",
            ),
            "server error": (
                {"status": 500, "headers": NO_RETRY, "error": {"message": ""}},
                openai.InternalServerError,
                "OpenAI API error 500.",
            ),
            "connection lost": (
                {"text": "你好", "disconnect": True},
                openai.APIConnectionError,
                "Could not reach the OpenAI API at 127.0.0.1",
            ),
        }
        llm = self.backend()
        for name, (reply, cause, message) in cases.items():
            with self.subTest(name):
                self.fake.reply = reply
                before = len(self.fake.requests)
                pieces, error = await self.failing_stream(llm)
                self.assert_plain_error(error, cause)
                self.assertIn(message, str(error))
                self.assertNotIn("\n", str(error))
                self.assertEqual("".join(pieces), reply.get("text", ""))
                self.assertEqual(len(self.fake.requests), before + 1)

    async def test_failures_reported_inside_the_stream_become_llm_errors(self):
        cases: dict[str, tuple[dict[str, Any], str]] = {
            "error event": (
                {"text": "你好", "stream_error": {"message": "The server\nis busy."}},
                "OpenAI reported an error while answering: The server is busy.",
            ),
            "response failed": (
                {"text": "你好", "failed": {"message": "Something broke."}},
                "OpenAI could not finish the response: Something broke.",
            ),
            # How gateways that imitate the API tend to report a failure.
            "error payload": (
                {"text": "你好", "stream_error": {"error": {"message": "No\nGPUs."}}},
                "OpenAI API error: No GPUs.",
            ),
        }
        llm = self.backend()
        for name, (reply, message) in cases.items():
            with self.subTest(name):
                self.fake.reply = reply
                pieces, error = await self.failing_stream(llm)
                self.assertNotIsInstance(error, LLMRefused)
                self.assertEqual(str(error), message)
                self.assertEqual("".join(pieces), "你好")

    def test_timeout_is_told_apart_from_other_connection_failures(self):
        # Not driven through the fake: the SDK would wait out its ten-minute
        # timeout, three times over.
        request = httpx2.Request("POST", "https://api.openai.com/v1/responses")
        error = translate_openai_error(openai.APITimeoutError(request=request))
        self.assertEqual(str(error), "OpenAI did not answer in time.")
        self.assertNotIsInstance(error, LLMRefused)

    async def test_a_server_that_is_not_the_api_is_named_as_such(self):
        # A proxy's sign-in page, or a server that only speaks chat completions.
        chunk = '{"id":"x","object":"chat.completion.chunk","choices":[{"delta":{"content":"hi"}}]}'
        replies: dict[str, Any] = {
            "web page": {"raw": "<html><body>Please sign in</body></html>"},
            "empty": {"raw": ""},
            "other json": {"raw": '{"ok": true}', "content_type": "application/json"},
            "a list": {"raw": "[1, 2]", "content_type": "application/json"},
            "broken events": {
                "raw": "event: response.created\ndata: {not json\n\n",
                "content_type": "text/event-stream",
            },
            "chat completions": {
                "raw": f"data: {chunk}\n\ndata: [DONE]\n\n",
                "content_type": "text/event-stream",
            },
            **NOT_JSON_AFTER_ALL,
        }
        llm = self.backend()
        for name, reply in replies.items():
            self.fake.reply = reply
            for label, call in (
                ("stream", lambda: collect(llm)),
                ("extract", lambda: llm.extract("Extract.", "…", Reminder)),
            ):
                with self.subTest(name, call=label):
                    with self.assertRaises(LLMError) as caught:
                        await call()
                    self.assertNotIsInstance(caught.exception, LLMRefused)
                    self.assertIn(
                        "did not answer like the OpenAI API", str(caught.exception)
                    )
                    self.assertIn("api_base", str(caught.exception))

    async def test_wrong_api_base_is_reported_as_not_found(self):
        llm = self.backend(api_base=f"{self.fake.base_url}/elsewhere")
        _, error = await self.failing_stream(llm)
        self.assert_plain_error(error, openai.NotFoundError)
        self.assertIn("does not know this model or endpoint", str(error))
        self.assertEqual(self.fake.requests, [])

    async def test_last_usage_reports_the_serving_model_and_cache_use(self):
        self.fake.reply = {
            "text": "好的。",
            "model": "test-model-2026-11-01",
            "usage": {
                "input_tokens": 5200,
                "input_tokens_details": {
                    "cached_tokens": 5000,
                    "cache_write_tokens": 120,
                },
                "output_tokens": 40,
            },
        }
        llm = self.backend()
        self.assertEqual(llm.last_usage, {})
        await collect(llm)
        self.assertEqual(
            llm.last_usage,
            {
                "served_by": "test-model-2026-11-01",
                "input_tokens": 5200,
                "output_tokens": 40,
                "cache_read_input_tokens": 5000,
                "cache_creation_input_tokens": 120,
            },
        )

    async def test_last_usage_holds_only_what_was_reported(self):
        llm = self.backend()
        self.fake.reply = {"text": "好的。", "usage": None}
        await collect(llm)
        self.assertEqual(llm.last_usage, {"served_by": "test-model"})
        # A server that imitates the API may send the totals without a breakdown.
        self.fake.reply = {"text": "好的。", "usage": {"input_tokens_details": None}}
        await collect(llm)
        self.assertEqual(
            llm.last_usage,
            {"served_by": "test-model", "input_tokens": 10, "output_tokens": 5},
        )

    async def test_extract_returns_a_validated_instance(self):
        self.fake.reply = REMINDER_JSON
        llm = self.backend()

        result = await llm.extract("Extract the reminder.", "半小时后买牛奶", Reminder)

        self.assertIsInstance(result, Reminder)
        self.assertEqual(result, REMINDER)
        self.assertEqual(llm.last_usage["served_by"], "test-model")
        self.assertEqual(len(self.fake.requests), 1)
        body = self.fake.requests[0].body
        self.assertFalse(body.get("stream"))
        self.assertEqual(body["model"], "test-model")
        self.assertEqual(body["instructions"], "Extract the reminder.")
        self.assertEqual(body["input"], [{"role": "user", "content": "半小时后买牛奶"}])
        self.assertIs(body["store"], False)
        # Not the budget for spoken replies: a memory update must fit.
        self.assertEqual(body["max_output_tokens"], EXTRACT_MAX_OUTPUT_TOKENS)
        self.assertNotIn("reasoning", body)
        text_format = body["text"]["format"]
        self.assertEqual(text_format["type"], "json_schema")
        self.assertEqual(text_format["name"], "Reminder")
        self.assertIs(text_format["strict"], True)
        self.assertEqual(
            set(text_format["schema"]["properties"]), {"title", "minutes", "tags"}
        )

    async def test_extract_uses_the_memory_model_when_set(self):
        self.fake.reply = REMINDER_JSON
        llm = self.backend(memory_model="test-memory-model")
        await llm.extract("Extract the reminder.", "半小时后买牛奶", Reminder)
        self.assertEqual(self.fake.requests[-1].body["model"], "test-memory-model")
        await collect(llm)
        self.assertEqual(self.fake.requests[-1].body["model"], "test-model")

    async def test_extract_rejects_unusable_output(self):
        cases: dict[str, tuple[Any, str]] = {
            "cut off": (
                {"text": REMINDER_JSON[:12], "incomplete": "max_output_tokens"},
                "unusable structured output",
            ),
            "budget spent on reasoning": (
                {"incomplete": "max_output_tokens"},
                "max_output_tokens",
            ),
            "not json": ("Sure! Here is the reminder.", "unusable structured output"),
            "wrong shape": (json.dumps({"title": "买牛奶"}), "minutes: Field required"),
            "nothing": ("", "No structured output"),
            "response failed": ({"failed": {"message": "Something broke."}}, "broke"),
        }
        llm = self.backend()
        for name, (reply, fragment) in cases.items():
            with self.subTest(name):
                self.fake.reply = reply
                with self.assertRaises(LLMError) as caught:
                    await llm.extract("Extract the reminder.", "…", Reminder)
                self.assertNotIsInstance(caught.exception, LLMRefused)
                self.assertIn(fragment, str(caught.exception))
                self.assertNotIn("\n", str(caught.exception))

    async def test_extract_reports_refusals_and_api_failures(self):
        llm = self.backend()
        self.fake.reply = {"refusal": "I can't help with that."}
        with self.assertRaises(LLMRefused):
            await llm.extract("Extract the reminder.", "…", Reminder)
        self.fake.reply = {"status": 401}
        with self.assertRaises(LLMError) as caught:
            await llm.extract("Extract the reminder.", "…", Reminder)
        self.assert_plain_error(caught.exception, openai.AuthenticationError)
        self.assertIn("OPENAI_API_KEY", str(caught.exception))


class BrainEndToEndTests(OfflineCase):
    """The brain with a real backend: history replay and time tags on the wire."""

    async def converse(
        self, fake: FakeLLMServer, provider: str, model: str
    ) -> tuple[list[str], list[dict[str, Any]]]:
        """Ask two questions in one session; the answers and both request bodies."""
        scripted = iter(["你好，小明。", "你叫小明。"])
        fake.reply = lambda body, headers: next(scripted)
        settings = Settings(
            provider=provider,
            model=model,
            api_key="test-key",
            api_base=fake.base_url,
            data_dir=self.scratch,
        )
        store = Store(":memory:")
        self.addCleanup(store.close)
        llm = get_llm(settings)
        self.addAsyncCleanup(llm.close)
        brain = Brain(settings, store, llm)
        answers = [await brain.ask("我叫小明。"), await brain.ask("我叫什么名字？")]
        return answers, [request.body for request in fake.requests]

    def assert_replayed(self, answers: list[str], turns: list[list[dict]]) -> None:
        first, second = turns
        self.assertEqual(answers, ["你好，小明。", "你叫小明。"])
        self.assertEqual([m["role"] for m in first], ["user"])
        self.assertEqual([m["role"] for m in second], ["user", "assistant", "user"])
        # The second request repeats the first exchange word for word, which is
        # also what lets a provider reuse its cache of the conversation so far.
        self.assertEqual(second[0], first[0])
        self.assertEqual(second[1]["content"], "你好，小明。")
        for message, query in (
            (second[0], "我叫小明。"),
            (second[2], "我叫什么名字？"),
        ):
            self.assertRegex(message["content"], TIME_TAG)
            self.assertEqual(TIME_TAG.sub("", message["content"]), query)

    async def test_claude_replays_the_first_exchange_with_time_tags(self):
        async with FakeAnthropic() as fake:
            answers, bodies = await self.converse(fake, "claude", "")
        self.assert_replayed(answers, [body["messages"] for body in bodies])
        self.assertEqual(bodies[0]["system"], bodies[1]["system"])
        self.assertEqual(bodies[0]["system"][0]["cache_control"], EPHEMERAL)

    async def test_openai_replays_the_first_exchange_with_time_tags(self):
        async with FakeOpenAI() as fake:
            answers, bodies = await self.converse(fake, "openai", "test-model")
        self.assert_replayed(answers, [body["input"] for body in bodies])
        self.assertTrue(bodies[0]["instructions"])
        self.assertEqual(bodies[0]["instructions"], bodies[1]["instructions"])


class FakeServerTests(BackendCase):
    """The fakes themselves, where a slip would make other tests lie or crawl."""

    fake_class = FakeAnthropic
    provider = "claude"

    async def test_base_url_needs_a_running_server(self):
        idle = FakeOpenAI()
        with self.assertRaises(RuntimeError):
            _ = idle.base_url
        async with idle:
            self.assertRegex(idle.base_url, r"^http://127\.0\.0\.1:\d+/v1$")
        with self.assertRaises(RuntimeError):
            _ = idle.base_url
        self.assertRegex(self.fake.base_url, r"^http://127\.0\.0\.1:\d+$")

    async def test_a_failing_script_fails_the_request_at_once(self):
        self.fake.reply = lambda body, headers: 1 / 0
        _, error = await self.failing_stream(self.backend())
        self.assertIn("ZeroDivisionError", str(error))
        # One request: the SDK was told not to retry.
        self.assertEqual(len(self.fake.requests), 1)

    async def test_replies_may_be_awaited_and_headers_ignore_case(self):
        async def reply(body: dict[str, Any], headers: Any) -> str:
            return f"awaited for {body['model']}"

        self.fake.reply = reply
        pieces = await collect(self.backend())
        self.assertEqual("".join(pieces), "awaited for claude-opus-5-6")
        headers = self.fake.requests[0].headers
        self.assertTrue(headers["anthropic-version"])
        self.assertEqual(headers["ANTHROPIC-VERSION"], headers["anthropic-version"])


class FakeWireFormatTests(OfflineCase):
    """What the fakes put on the wire, held against the SDKs' own models.

    The SDKs read responses leniently, so a fake could be subtly wrong and the
    tests above would still pass. Validating strictly keeps the fakes honest,
    and flags them when an SDK upgrade changes what a response must contain.
    """

    async def exchange(
        self, fake: FakeLLMServer, body: dict[str, Any], query: str = ""
    ) -> tuple[int, list[dict[str, Any]]]:
        """Post ``body`` without an SDK: the status and each JSON payload sent."""
        url = fake.base_url + fake.path.removeprefix(fake.base_path) + query
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=body) as response:
                text = await response.text()
                if response.content_type != "text/event-stream":
                    return response.status, [json.loads(text)]
        payloads = []
        for block in text.strip().split("\n\n"):
            name, _, data = block.partition("\n")
            payloads.append(json.loads(data.removeprefix("data: ")))
            # Anthropic's SDK goes by the event name, OpenAI's by the type.
            self.assertEqual(name, f"event: {payloads[-1]['type']}")
        return response.status, payloads

    async def test_anthropic_payloads_are_valid_messages_and_events(self):
        events = TypeAdapter(anthropic.types.RawMessageStreamEvent)
        beta_events = TypeAdapter(anthropic.types.beta.BetaRawMessageStreamEvent)
        refusal = {"type": "refusal", "category": "cyber", "explanation": "No."}
        replies: list[Any] = [
            "你好，世界。",
            "",
            {"text": "先说一半", "stop_reason": "refusal", "stop_details": refusal},
            {"stop_reason": "refusal", "stop_details": refusal},
            {"text": "太长了", "stop_reason": "max_tokens"},
            {"text": "好的。", "usage": {"cache_read_input_tokens": 900}},
        ]
        request = {
            "model": "claude-opus-5-6",
            "max_tokens": 100,
            "messages": [{"role": "user", "content": "你好"}],
        }
        async with FakeAnthropic() as fake:
            for reply in replies:
                with self.subTest(reply=reply):
                    fake.reply = reply
                    _, (message,) = await self.exchange(fake, request)
                    anthropic.types.Message.model_validate(message, strict=True)
                    anthropic.types.beta.BetaMessage.model_validate(
                        message, strict=True
                    )
                    _, sent = await self.exchange(fake, {**request, "stream": True})
                    self.assertEqual(sent[0]["type"], "message_start")
                    self.assertEqual(sent[-1]["type"], "message_stop")
                    for event in sent:
                        if event["type"] != "ping":
                            events.validate_python(event, strict=True)
                            beta_events.validate_python(event, strict=True)
            for status in FakeAnthropic.ERROR_TYPES:
                with self.subTest(status=status):
                    fake.reply = {"status": status}
                    answered, (error,) = await self.exchange(fake, request)
                    self.assertEqual(answered, status)
                    anthropic.types.ErrorResponse.model_validate(error, strict=True)
            with self.subTest("the beta endpoint as older SDKs address it"):
                fake.reply = "你好，世界。"
                answered, _ = await self.exchange(fake, request, "?beta=true")
                self.assertEqual(answered, 200)

    async def test_openai_payloads_are_valid_responses_and_events(self):
        events = TypeAdapter(openai.types.responses.ResponseStreamEvent)
        replies: list[Any] = [
            "你好，世界。",
            "",
            {"refusal": "I can't help with that."},
            {"text": "先说一半", "incomplete": "max_output_tokens"},
            {"incomplete": "max_output_tokens"},
            {"text": "先说一半", "failed": {"message": "Something broke."}},
            {"text": "好的。", "usage": None},
            {"text": "好的。", "stream_error": {"message": "The server is busy."}},
        ]
        request = {
            "model": "test-model",
            "input": [{"role": "user", "content": "你好"}],
            "store": False,
        }
        async with FakeOpenAI() as fake:
            for reply in replies:
                for extra in ({}, {"reasoning": {"effort": "low"}}):
                    with self.subTest(reply=reply, **extra):
                        fake.reply = reply
                        _, (response,) = await self.exchange(fake, {**request, **extra})
                        openai.types.responses.Response.model_validate(
                            response, strict=True
                        )
                        _, sent = await self.exchange(
                            fake, {**request, **extra, "stream": True}
                        )
                        self.assertEqual(sent[0]["type"], "response.created")
                        self.assertEqual(
                            [event["sequence_number"] for event in sent],
                            list(range(len(sent))),
                        )
                        for event in sent:
                            events.validate_python(event, strict=True)
            for status in FakeOpenAI.ERRORS:
                with self.subTest(status=status):
                    fake.reply = {"status": status}
                    answered, (error,) = await self.exchange(fake, request)
                    self.assertEqual(answered, status)
                    self.assertEqual(list(error), ["error"])
                    openai.types.ErrorObject.model_validate(error["error"], strict=True)


class BadAddress(unittest.TestCase):
    """An address only the HTTP library finds fault with ends in one line."""

    def test_it_is_said_without_repeating_the_address(self):
        for provider, name in (("claude", "ANTHROPIC"), ("openai", "OPENAI")):
            for env, base in (
                ({}, "https://192.168.1.300:8080/v1"),
                ({f"{name}_BASE_URL": "https://bob:Pa/ss@gw.example/v1"}, ""),
            ):
                settings = Settings(provider=provider, api_key="k", api_base=base)
                with self.subTest(provider, env=env), mock.patch.dict(os.environ, env):
                    with self.assertRaises(LLMError) as caught:
                        get_llm(settings)
                    self.assertIn("api_base", str(caught.exception))
                    self.assertNotIn("Pa", str(caught.exception).split("proxy")[0])


if __name__ == "__main__":
    unittest.main()
