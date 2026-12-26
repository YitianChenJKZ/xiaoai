"""The whole system against stand-ins for the Xiaomi cloud and the model APIs.

Everything under test is the real code: the unpatched ``miservice`` client, the
speaker gateway, the engine, the brain, the SQLite store, and the official
Anthropic / OpenAI SDKs talking HTTP to local servers. Only the two remote ends
are simulated: ``FakeMiCloud`` plays the Xiaomi account with its speaker, and
``FakeAnthropic`` / ``FakeOpenAI`` play the model providers.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import errno
import io
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import aiohttp
import aiohttp.web
from aiohttp import web
import miservice

from fakes.llm import FakeAnthropic, FakeOpenAI
from fakes.micloud import PROFILE, FakeMiCloud

from xiaobrain import cli
from xiaobrain.brain import Brain
from xiaobrain.check import run_check
from xiaobrain.config import Settings
from xiaobrain.engine import Engine
from xiaobrain.llm import LLMError, get_llm
from xiaobrain.speaker.xiaomi import (
    RENEW_EVERY,
    KeepingTokenStore,
    LoginRejected,
    SpeakerError,
    XiaomiSpeaker,
    _native_action,
    bootstrap_token,
    export_token,
)
from xiaobrain.store import Store

MEMORY_UPDATE = {
    "summary": "主人让记住下周五看牙医，还聊了笑话。",
    "add": ["主人 2027 年 1 月 1 日上午要去看牙医"],
    "update": [],
    "remove": [],
}


_AMBIENT = re.compile(r"^(ANTHROPIC|OPENAI|XIAOBRAIN)_|_PROXY$", re.IGNORECASE)


def isolate(test: unittest.TestCase) -> None:
    """Keep the developer's own keys, settings and proxies out of the test."""
    env = {k: v for k, v in os.environ.items() if not _AMBIENT.search(k)}
    patcher = patch.dict(os.environ, {**env, "NO_PROXY": "*"}, clear=True)
    patcher.start()
    test.addCleanup(patcher.stop)


def is_extraction(body: dict) -> bool:
    """Memory distillation asks for a JSON schema; spoken replies do not."""
    return bool((body.get("output_config") or {}).get("format") or body.get("text"))


def system_text(body: dict) -> str:
    if "instructions" in body:  # OpenAI
        return body["instructions"]
    return "\n".join(block["text"] for block in body["system"])


def user_texts(body: dict) -> list[str]:
    items = body.get("messages") or body.get("input")
    return [m["content"] for m in items if m["role"] == "user"]


def break_network(speaker):
    """Make every request of this speaker fail to connect until restored."""
    session = speaker.session
    working = session._request
    state = {"down": True}

    async def flaky(method, url, **kwargs):
        if state["down"]:
            raise aiohttp.ClientConnectionError("network unreachable")
        return await working(method, url, **kwargs)

    session._request = flaky
    return lambda: state.update(down=False)


def script_history(cloud, *answers):
    """Let the conversation API give these answers first, then work normally."""
    key = ("GET", PROFILE, "/device_profile/v2/conversation")
    real = cloud._routes[key]
    pending = list(answers)

    async def scripted(request):
        if pending:
            return pending.pop(0)
        return await real(request)

    cloud._routes[key] = scripted
    return pending


class Household:
    """One run of the service against the fake cloud, as `xiaobrain run` wires it."""

    def __init__(
        self, test, cloud, llm_server, provider, data_dir, network="", **options
    ):
        self.cloud = cloud
        defaults = {
            "account": cloud.username,
            "password": cloud.password,
            "provider": provider,
            "api_key": "test-key",
            "api_base": llm_server.base_url,
            "data_dir": str(data_dir),
            "timezone": "Asia/Shanghai",
            "poll_interval": 0.02,
        }
        self.settings = Settings(**{**defaults, **options})
        self.store = cli.open_store(self.settings)
        self.llm = get_llm(self.settings)
        self.brain = Brain(self.settings, self.store, self.llm)
        # ``network`` names where this run sits, for a cloud that does not
        # renew logins from everywhere (``cloud.distrusted_networks``).
        headers = {"X-Network": network} if network else {}
        session = cloud.session(headers=headers)
        self.speaker = XiaomiSpeaker(self.settings, session=session)
        self.speaker.backoff = 0.01
        self.speaker.pace = 0.01
        self.speaker.watch = False
        self.engine = Engine(self.settings, self.store, self.brain, self.speaker)
        self.task: asyncio.Task | None = None
        self.closed = False
        test.addAsyncCleanup(self.stop)

    async def start(self) -> None:
        self.task = asyncio.create_task(self.engine.run())
        await self.until(lambda: self.speaker.last_poll_ms, "the first poll")

    async def stop(self) -> None:
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            self.task = None
        if not self.closed:
            self.closed = True
            await self.llm.close()
            self.store.close()

    async def until(self, condition, what: str, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while not condition():
            if self.task and self.task.done():
                self.task.result()
            if time.monotonic() > deadline:
                raise AssertionError(f"timed out waiting for {what}")
            await asyncio.sleep(0.01)

    async def say_to_speaker(
        self, query: str, answer: str = "小爱自己的回答", plays: bool = False
    ) -> None:
        """A person speaks; wait until the service has dealt with it."""
        before = len(self.store.recent_utterances(500))
        self.cloud.hear(query, answer, plays=plays)

        def logged() -> bool:
            # Not just "something new": the wake-up after the previous answer
            # also arrives as an utterance, a moment later.
            new = self.store.recent_utterances(500)[before:]
            return any(u["query"] == query for u in new)

        await self.until(logged, f"hearing {query!r}")
        await self.engine.idle()


class EndToEnd(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        isolate(self)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name) / "data"
        self.cloud = FakeMiCloud()
        await self.cloud.start()
        self.addAsyncCleanup(self.cloud.stop)

    async def model_server(self, kind):
        server = kind()
        await server.start()
        self.addAsyncCleanup(server.stop)

        def reply(body, headers):
            if is_extraction(body):
                return json.dumps(MEMORY_UPDATE, ensure_ascii=False)
            question = user_texts(body)[-1]
            if "牙医" in question and "看牙医" in system_text(body):
                return "你一月一日上午要去看牙医。"
            if "笑话" in question:
                return "好的。为什么程序员分不清万圣节和圣诞节？因为八进制的三十一等于十进制的二十五！"
            if "垃圾" in question:
                return "垃圾车周二和周五早上七点来。"
            return "我记下了。"

        server.reply = reply
        return server

    async def conversation(self, provider: str, kind) -> None:
        server = await self.model_server(kind)
        cloud = self.cloud
        cloud.hear("这句话是服务启动之前说的")
        home = Household(self, cloud, server, provider, self.data)
        home.store.put_document("家庭备忘.md", "垃圾车每周二和周五早上七点来。", 10_000)
        await home.start()

        # 1. Logged in with the password once, found the only speaker by itself.
        self.assertEqual(cloud.password_logins, 1)
        self.assertEqual(home.speaker.describe()["hardware"], "LX06")
        self.assertEqual(home.speaker.device_id, "fake-device-id")
        # What was said before the service started is not answered.
        self.assertEqual(server.requests, [])

        # 2. A question: the built-in answer is cut off, the model's is spoken,
        #    and the microphone is re-opened for a follow-up.
        cloud.native_seconds = 30.0
        await home.say_to_speaker("给我讲个笑话")
        self.assertEqual(
            "".join(cloud.spoken),
            "好的。为什么程序员分不清万圣节和圣诞节？因为八进制的三十一等于十进制的二十五！",
        )
        kinds = [kind for kind, _ in cloud.events]
        heard_at = len(kinds) - 1 - kinds[::-1].index("heard")
        pause_at, tts_at = kinds.index("pause"), kinds.index("tts")
        self.assertLess(pause_at, tts_at)
        self.assertLess(heard_at, pause_at)
        self.assertEqual(cloud.actions[-1]["in"], [])
        self.assertEqual((cloud.actions[-1]["siid"], cloud.actions[-1]["aiid"]), (5, 3))
        # The other way to wake it is heard as "小爱同学", which is not a question.
        await home.speaker.wake("command")
        await home.until(
            lambda: home.store.recent_utterances()[-1]["route"] == "ignore",
            "the wake word to be ignored",
        )
        self.assertEqual(len(server.requests), 1)

        body = server.requests[0].body
        self.assertEqual(body["model"], home.settings.model)
        self.assertIn("垃圾车每周二和周五早上七点来", system_text(body))
        self.assertRegex(
            user_texts(body)[0], r"^\[\d{4}-\d\d-\d\d \d\d:\d\d \w+\] 给我讲个笑话$"
        )

        # 3. A device command stays with the built-in assistant.
        spoken = len(cloud.spoken)
        await home.say_to_speaker("打开客厅的灯", "好的，灯已打开")
        self.assertEqual(len(cloud.spoken), spoken)
        self.assertEqual(len(server.requests), 1)

        # 4. Uploaded context is used, and the follow-up carries the history.
        await home.say_to_speaker("垃圾车什么时候来")
        self.assertEqual(cloud.spoken[-1], "垃圾车周二和周五早上七点来。")
        self.assertEqual(len(user_texts(server.requests[-1].body)), 2)
        await home.say_to_speaker("记住我下周五上午要去看牙医")

        # 5. The service token expires: it is renewed without the password.
        cloud.expire_service_tokens()
        await home.say_to_speaker("再讲个笑话")
        self.assertEqual(cloud.password_logins, 1)
        self.assertGreaterEqual(cloud.passtoken_logins, 1)
        self.assertIn("八进制", cloud.spoken[-1])

        # 6. The conversation ends; it is distilled into long-term memory.
        self.assertEqual(await home.brain.consolidate_due(force=True), 1)
        self.assertEqual([m.text for m in home.store.memories()], MEMORY_UPDATE["add"])
        extraction = next(r.body for r in server.requests if is_extraction(r.body))
        self.assertIn(
            "记住我下周五上午要去看牙医", json.dumps(extraction, ensure_ascii=False)
        )
        self.assertIn("看牙医", (self.data / "memory.md").read_text())
        transcript = next((self.data / "transcripts").glob("*.md")).read_text()
        self.assertIn("**Person**: 给我讲个笑话", transcript)
        await home.stop()

        # 7. Restart, as a cloud host would after a deploy: same data directory.
        logins = cloud.password_logins
        again = Household(self, cloud, server, provider, self.data, password="")
        await again.start()
        self.assertEqual(cloud.password_logins, logins)  # the saved token was enough
        # Every login, renewals included, came from the same device identity.
        self.assertEqual(len(set(cloud.login_device_ids)), 1)
        asked = len(server.requests)
        await again.say_to_speaker("我什么时候看牙医来着")
        self.assertEqual(cloud.spoken[-1], "你一月一日上午要去看牙医。")
        body = server.requests[asked].body
        self.assertIn("主人 2027 年 1 月 1 日上午要去看牙医", system_text(body))
        self.assertIn("主人让记住下周五看牙医", system_text(body))
        self.assertEqual(len(user_texts(body)), 1)  # a new conversation
        turns = again.store.recent_turns(100)
        self.assertEqual(len({t.session_id for t in turns}), 2)
        self.assertEqual(sum(t.role == "user" for t in turns), 5)

    async def test_claude_household(self):
        await self.conversation("claude", FakeAnthropic)

    async def test_openai_household(self):
        await self.conversation("openai", FakeOpenAI)

    async def test_talking_over_the_answer(self):
        server = await self.model_server(FakeAnthropic)
        long_answer = "第一句话说完了。" + "这是很长的一段话。" * 40
        server.reply = lambda body, headers: (
            "好，换一个。" if len(user_texts(body)) > 1 else long_answer
        )
        self.cloud.seconds_per_char = 0.004
        home = Household(
            self, self.cloud, server, "claude", self.data, continuous=False
        )
        await home.start()
        self.cloud.hear("讲个长故事")
        await home.until(lambda: self.cloud.spoken, "the answer to start")
        await asyncio.sleep(0.05)
        await home.say_to_speaker("换一个话题")
        turns = home.store.recent_turns()
        self.assertEqual(
            [t.role for t in turns], ["user", "assistant", "user", "assistant"]
        )
        self.assertTrue(turns[1].meta["interrupted"])
        self.assertLess(len(turns[1].text), len(long_answer))
        self.assertEqual(self.cloud.spoken[-1], "好，换一个。")
        second = server.requests[1].body
        self.assertTrue(second["messages"][1]["content"].endswith("[interrupted]"))

    async def test_a_damaged_token_secret_does_not_cost_a_good_saved_login(self):
        server = await self.model_server(FakeAnthropic)
        laptop = Household(self, self.cloud, server, "claude", self.data)
        await laptop.start()
        secret = export_token(laptop.settings.token_path)
        await laptop.stop()
        host_data = Path(self.tmp.name) / "host"
        token_file = host_data / "mi.token"
        # Cut short on its way, as a long line pasted at a terminal prompt is.
        cut = secret[: len(secret) // 2]
        with self.assertRaisesRegex(SpeakerError, "cut short"):
            bootstrap_token(token_file, cut)  # nothing to fall back on yet
        self.assertFalse(token_file.exists())
        self.assertTrue(bootstrap_token(token_file, secret))
        saved = token_file.read_text()
        # Later the secret is stored again, damaged: the login on the disk is
        # as good as before and stays in use.
        with self.assertLogs("xiaobrain.speaker", "WARNING") as logged:
            self.assertFalse(bootstrap_token(token_file, cut))
        self.assertIn("stays in use", logged.output[0])
        self.assertEqual(token_file.read_text(), saved)
        # A file that is there but holds no login (emptied by a full disk, cut
        # short by hand) is no reason to skip the good secret the service has
        # been given: it could not start from that file.
        for content in ("", saved[: len(saved) // 2], '{"micoapi": ["a", "b"]}'):
            with self.subTest(content=content[:20]):
                token_file.write_text(content)
                self.assertTrue(bootstrap_token(token_file, secret))
                self.assertEqual(json.loads(token_file.read_text()), json.loads(saved))
        self.assertFalse(bootstrap_token(token_file, secret))
        with patch.dict(os.environ, {"XIAOBRAIN_MI_TOKEN": cut}):
            with self.assertLogs("xiaobrain.speaker", "WARNING"):
                host = Household(
                    self,
                    self.cloud,
                    server,
                    "claude",
                    host_data,
                    account="",
                    password="",
                )
                await host.start()
            await host.say_to_speaker("给我讲个笑话")
        self.assertIn("八进制", self.cloud.spoken[-1])
        # When that saved login runs out, the owner who has just stored a new
        # secret must be told that the secret is the trouble.
        self.cloud.expire_service_tokens()
        self.cloud.expire_pass_tokens()
        self.cloud.hear("还在吗")
        await host.until(
            lambda: "xiaobrain login" in host.speaker.last_error, "the hint"
        )
        self.assertIn(
            "Note: XIAOBRAIN_MI_TOKEN is not valid (it may have been cut short)",
            host.speaker.last_error,
        )

    async def test_cloud_host_starts_from_an_exported_token(self):
        # On a personal computer: log in once and export the token.
        server = await self.model_server(FakeAnthropic)
        laptop = Household(self, self.cloud, server, "claude", self.data)
        await laptop.start()
        secret = export_token(laptop.settings.token_path)
        await laptop.stop()

        # On the cloud host: no password, no terminal, only the secret.
        host_data = Path(self.tmp.name) / "host"
        self.assertTrue(bootstrap_token(host_data / "mi.token", secret))
        host = Household(
            self, self.cloud, server, "claude", host_data, account="", password=""
        )
        await host.start()
        await host.say_to_speaker("给我讲个笑话")
        self.assertIn("八进制", self.cloud.spoken[-1])
        self.assertEqual(self.cloud.password_logins, 1)

        # Even when the passToken dies too, the token file is kept and the
        # status says what to do instead of the process dying.
        self.cloud.expire_service_tokens()
        self.cloud.expire_pass_tokens()
        self.cloud.hear("还在吗")
        await host.until(
            lambda: "xiaobrain login" in host.speaker.last_error, "the hint"
        )
        self.assertTrue((host_data / "mi.token").exists())
        self.assertFalse(host.task.done())
        # With no password to offer, none is posted: no failed login is added
        # to the account while the service waits for a new token.
        self.assertNotIn("login-failed", [kind for kind, _ in self.cloud.events])
        self.assertEqual(self.cloud.password_logins, 1)

    async def test_a_network_outage_is_not_a_login_problem(self):
        server = await self.model_server(FakeAnthropic)
        home = Household(self, self.cloud, server, "claude", self.data)
        await home.start()
        await home.speaker.login()  # both services, so the wake-up needs none
        token_file = self.data / "mi.token"
        before = json.loads(token_file.read_text())
        logins = len(self.cloud.login_device_ids)
        restore = break_network(home.speaker)
        await home.until(lambda: home.speaker._failures >= 4, "failed polls")
        # Nothing was thrown away and nobody was asked to log in again.
        self.assertEqual(json.loads(token_file.read_text()), before)
        in_memory = json.loads(json.dumps(home.speaker.account.token))
        self.assertEqual(in_memory, before)
        self.assertEqual(home.speaker.account.needs_person, "")
        self.assertEqual(home.speaker.last_error, "network unreachable")
        self.assertEqual(home.speaker.describe()["last_error"], "network unreachable")
        restore()
        await home.say_to_speaker("给我讲个笑话")
        self.assertIn("八进制", self.cloud.spoken[-1])
        self.assertEqual(home.speaker.last_error, "")
        self.assertEqual(len(self.cloud.login_device_ids), logins)

    async def test_odd_answers_do_not_cost_a_host_its_only_token(self):
        # A host that cannot renew: no password there, and Xiaomi refuses the
        # saved login from its network. Its service tokens still work.
        server = await self.model_server(FakeAnthropic)
        laptop = Household(self, self.cloud, server, "claude", self.data)
        await laptop.start()
        await laptop.speaker.login()  # as `xiaobrain login` does: both services
        await laptop.stop()
        self.cloud.expire_pass_tokens()
        host = Household(
            self, self.cloud, server, "claude", self.data, account="", password=""
        )
        await host.start()
        token_file = self.data / "mi.token"
        blips = {
            "one 403": [web.Response(status=403, text="Forbidden")],
            "a web page": [
                web.Response(text="<html>busy</html>", content_type="text/html")
            ],
            "two 502": [web.Response(status=502), web.Response(status=502)],
        }
        for label, answers in blips.items():
            with self.subTest(label):
                pending = script_history(self.cloud, *answers)
                await host.until(lambda: not pending, "the odd answers")
                said = len(self.cloud.spoken)
                await host.say_to_speaker("给我讲个笑话")
                self.assertEqual(len(self.cloud.spoken), said + 1)
                self.assertIn("micoapi", json.loads(token_file.read_text()))
        # The refused renewal is reported even though hearing still works.
        self.assertIn("has expired", host.speaker.describe()["last_error"])
        self.assertNotIn("login-failed", [kind for kind, _ in self.cloud.events])

    async def test_a_refused_login_is_not_retried_after_our_own_writes(self):
        # The password stops being accepted; later both service tokens expire
        # while an answer is being spoken (say, then wake-up).
        server = await self.model_server(FakeAnthropic)
        home = Household(self, self.cloud, server, "claude", self.data, continuous=True)
        await home.start()
        await home.speaker.login()
        self.cloud.password = "changed-elsewhere"
        self.cloud.expire_pass_tokens()
        self.cloud.expire_service_tokens()
        self.cloud.hear("给我讲个笑话")
        await home.until(
            lambda: "rejected the account or password" in home.speaker.last_error,
            "the refusal to be reported",
        )
        await home.engine.idle()
        await asyncio.sleep(0.3)  # several more listening cycles
        failed = [kind for kind, _ in self.cloud.events].count("login-failed")
        self.assertEqual(failed, 1)

    async def test_a_new_token_file_ends_every_wait_for_it(self):
        # A login that has run out is what the service waits for a person
        # with, and the waits are long: a minute between polls, and up to a
        # quarter of an hour between attempts to connect after a restart. The
        # person who has just copied the new file there is not made to sit
        # them out. (These are the waits of a real deployment.)
        server = await self.model_server(FakeAnthropic)
        laptop = Household(self, self.cloud, server, "claude", self.data)
        await laptop.start()
        await laptop.speaker.login()
        await laptop.stop()
        host_data = Path(self.tmp.name) / "host"
        host_data.mkdir()
        host_token = host_data / "mi.token"
        host_token.write_text((self.data / "mi.token").read_text())

        def service() -> Household:
            host = Household(
                self, self.cloud, server, "claude", host_data, account="", password=""
            )
            host.speaker.backoff = 1.0
            return host

        def run_out() -> None:
            self.cloud.expire_service_tokens()
            self.cloud.expire_pass_tokens()

        async def copy_new_login() -> None:
            await self.log_in_at_home(laptop)
            host_token.write_text((self.data / "mi.token").read_text())

        # While it listens.
        host = service()
        await host.start()
        run_out()
        await host.until(
            lambda: "xiaobrain login" in host.speaker.last_error, "the hint"
        )
        await copy_new_login()
        await host.until(lambda: not host.speaker.last_error, "hearing again")
        await host.stop()

        # Restarted with a login that has run out meanwhile.
        run_out()
        host = service()
        host.task = asyncio.create_task(host.engine.run())
        await host.until(lambda: "xiaobrain login" in host.engine.last_error, "why")
        await copy_new_login()
        await host.until(lambda: host.engine.state == "listening", "the new login")
        await host.stop()

        # Started without any login; the first one arrives later, half of it
        # at first, which is no reason to ask Xiaomi for anything.
        text = host_token.read_text()
        host_token.unlink()
        requests = self.cloud.login_requests
        host = service()
        host.task = asyncio.create_task(host.engine.run())
        await host.until(lambda: "No Xiaomi login yet" in host.engine.last_error, "why")
        host_token.write_text(text[: len(text) // 2])
        await asyncio.sleep(1.2)
        self.assertEqual(host.engine.state, "waiting for speaker")
        host_token.write_text(text)
        await host.until(lambda: host.engine.state == "listening", "the first login")
        self.assertEqual(self.cloud.login_requests, requests)

    async def test_the_speaker_is_quiet_only_while_nobody_is_answered(self):
        server = await self.model_server(FakeAnthropic)
        home = Household(self, self.cloud, server, "claude", self.data, idle_volume=4)
        box = self.cloud.speakers[0]
        await home.start()
        await home.until(lambda: box.volume == 4, "the volume to go down")
        await home.say_to_speaker("给我讲个笑话")
        levels = [v for kind, v in self.cloud.events if kind in ("volume", "tts")]
        self.assertEqual(levels[:2], [4, 30])
        self.assertEqual(box.volume, 4)
        await home.say_to_speaker("今天天气怎么样")
        self.assertEqual(box.volume, 30)  # the built-in answer is to be heard
        await home.say_to_speaker("给我讲个笑话")
        self.assertEqual(box.volume, 4)
        await home.stop()
        self.assertEqual(box.volume, 30)

    async def test_the_same_dead_file_copied_again_costs_nothing(self):
        # A host that cannot renew, with a login whose tokens have run out.
        # A request to the speaker has its token rejected, so the host takes
        # that token out of the file. The owner (or a sync job) copies the
        # very same file there again and again: it differs from what the
        # host has written, but it brings nothing, and is no reason to ask
        # Xiaomi for a login once more.
        host, host_token, good, _ = await self.working_host_that_cannot_renew()
        self.cloud.expire_service_tokens()
        self.assertFalse(await self.speaks(host, "第一句"))
        await host.until(
            lambda: "xiaobrain login" in host.speaker.last_error, "the hint"
        )
        self.assertNotIn("micoapi", json.loads(host_token.read_text()))
        requests = self.cloud.login_requests
        for _ in range(3):
            host_token.write_text(good)
            self.assertFalse(await self.speaks(host, "还是不行"))
            await asyncio.sleep(0.1)  # some listening cycles
            self.assertIn("xiaobrain login", host.speaker.describe()["last_error"])
        self.assertEqual(self.cloud.login_requests, requests)
        self.assertEqual(host.speaker.account.taken_up, 1)

    async def test_a_new_token_file_is_picked_up_without_a_restart(self):
        server = await self.model_server(FakeAnthropic)
        laptop = Household(self, self.cloud, server, "claude", self.data)
        await laptop.start()
        await laptop.stop()
        host_data = Path(self.tmp.name) / "host"
        host_data.mkdir()
        host_token = host_data / "mi.token"
        host_token.write_text((self.data / "mi.token").read_text())
        host = Household(
            self, self.cloud, server, "claude", host_data, account="", password=""
        )
        await host.start()
        # The login dies completely; the status says what to do.
        self.cloud.expire_service_tokens()
        self.cloud.expire_pass_tokens()
        await host.until(
            lambda: "xiaobrain login" in host.speaker.last_error, "the hint"
        )
        # At home: log in again (same device identity), copy the file over.
        fresh = XiaomiSpeaker(laptop.settings, session=self.cloud.session())
        await fresh.connect()
        self.assertTrue(await fresh.login())
        host_token.write_text((self.data / "mi.token").read_text())
        await host.say_to_speaker("给我讲个笑话")
        self.assertIn("八进制", self.cloud.spoken[-1])
        self.assertEqual(host.speaker.describe()["last_error"], "")

    async def test_a_copied_token_with_the_same_login_is_used_at_once(self):
        # The usual way out when a host cannot renew: at home the saved login
        # still works, so `xiaobrain login` needs no password and the file it
        # writes has the same passToken with fresh service tokens. The host
        # must use those, not conclude that nothing changed.
        self.cloud.distrusted_networks.add("datacentre")
        server = await self.model_server(FakeAnthropic)
        laptop = Household(self, self.cloud, server, "claude", self.data)
        await laptop.start()
        await laptop.speaker.login()
        await laptop.stop()
        home_token = self.data / "mi.token"
        host_data = Path(self.tmp.name) / "host"
        host_data.mkdir()
        host_token = host_data / "mi.token"
        host_token.write_text(home_token.read_text())
        host = Household(
            self,
            self.cloud,
            server,
            "claude",
            host_data,
            network="datacentre",
            account="",
            password="",
        )
        await host.start()
        self.cloud.expire_service_tokens()
        await host.until(
            lambda: "xiaobrain login" in host.speaker.last_error, "the hint"
        )
        # At home: the saved login renews both services without a password.
        before = json.loads(home_token.read_text())
        passwords = self.cloud.password_logins
        fresh = XiaomiSpeaker(laptop.settings, session=self.cloud.session())
        await fresh.connect()
        self.assertTrue(await fresh.login())
        after = json.loads(home_token.read_text())
        self.assertEqual(self.cloud.password_logins, passwords)
        self.assertEqual(after["passToken"], before["passToken"])
        self.assertNotEqual(after["micoapi"], before["micoapi"])
        refused = [kind for kind, _ in self.cloud.events].count("login-failed")
        host_token.write_text(home_token.read_text())
        await host.say_to_speaker("给我讲个笑话")
        self.assertIn("八进制", self.cloud.spoken[-1])
        self.assertEqual(host.speaker.describe()["last_error"], "")
        # The host asked for no login of its own: it used what the file brought.
        self.assertEqual(
            [kind for kind, _ in self.cloud.events].count("login-failed"), refused
        )
        self.assertEqual(
            json.loads(host_token.read_text())["micoapi"], after["micoapi"]
        )

    async def blocked_host(self):
        """A host that cannot renew its login and waits for a person, and the
        home computer whose login still works."""
        self.cloud.distrusted_networks.add("datacentre")
        server = await self.model_server(FakeAnthropic)
        laptop = Household(self, self.cloud, server, "claude", self.data)
        await laptop.start()
        await laptop.speaker.login()
        await laptop.stop()
        host_data = Path(self.tmp.name) / "host"
        host_data.mkdir()
        (host_data / "mi.token").write_text((self.data / "mi.token").read_text())
        host = Household(
            self,
            self.cloud,
            server,
            "claude",
            host_data,
            network="datacentre",
            account="",
            password="",
        )
        await host.start()
        self.cloud.expire_service_tokens()
        await host.until(
            lambda: "xiaobrain login" in host.speaker.last_error, "the hint"
        )
        return laptop, host, host_data / "mi.token"

    async def log_in_at_home(self, laptop) -> dict:
        fresh = XiaomiSpeaker(laptop.settings, session=self.cloud.session())
        await fresh.connect()
        self.assertTrue(await fresh.login())
        return json.loads((self.data / "mi.token").read_text())

    async def test_a_copied_login_gets_a_renewal_of_its_own(self):
        # The host's login has run out and it has been failing for a while.
        # The file that arrives holds a good login whose service tokens are
        # stale (an export from some days ago). Their refusal is the first
        # one for this login and is answered with a renewal at once, not
        # after the long wait between attempts of a run of failures.
        server = await self.model_server(FakeAnthropic)
        laptop = Household(self, self.cloud, server, "claude", self.data)
        await laptop.start()
        await laptop.speaker.login()
        await laptop.stop()
        host_data = Path(self.tmp.name) / "host"
        host_data.mkdir()
        host_token = host_data / "mi.token"
        host_token.write_text((self.data / "mi.token").read_text())
        host = Household(
            self, self.cloud, server, "claude", host_data, account="", password=""
        )
        await host.start()
        self.cloud.expire_service_tokens()
        self.cloud.expire_pass_tokens()
        await host.until(
            lambda: "xiaobrain login" in host.speaker.last_error, "the hint"
        )
        await self.log_in_at_home(laptop)
        self.cloud.expire_service_tokens()  # the new passToken stays good
        refused = []
        recover = host.speaker._recover

        async def counting(error):
            refused.append(str(error))
            await recover(error)

        host.speaker._recover = counting
        host.speaker._failures = 20  # the next attempt of this run is far off
        renewals = self.cloud.passtoken_logins
        host_token.write_text((self.data / "mi.token").read_text())
        await host.say_to_speaker("给我讲个笑话")
        self.assertIn("八进制", self.cloud.spoken[-1])
        self.assertLessEqual(len(refused), 2, refused)
        self.assertGreater(self.cloud.passtoken_logins, renewals)
        self.assertEqual(host.speaker.last_error, "")
        self.assertEqual(self.cloud.password_logins, 2)  # both made at home

    async def working_host_that_cannot_renew(self):
        """A host on a network Xiaomi renews no login from, hearing on a good
        file; also an older export of the same login, whose tokens are dead."""
        self.cloud.distrusted_networks.add("datacentre")
        server = await self.model_server(FakeAnthropic)
        laptop = Household(self, self.cloud, server, "claude", self.data)
        await laptop.start()
        await laptop.speaker.login()
        await laptop.stop()
        older = (self.data / "mi.token").read_text()
        self.cloud.expire_service_tokens()
        await self.log_in_at_home(laptop)
        good = (self.data / "mi.token").read_text()
        host_data = Path(self.tmp.name) / "host"
        host_data.mkdir()
        host_token = host_data / "mi.token"
        host_token.write_text(good)
        host = Household(
            self,
            self.cloud,
            server,
            "claude",
            host_data,
            network="datacentre",
            account="",
            password="",
        )
        await host.start()
        await host.say_to_speaker("给我讲个笑话")
        return host, host_token, good, older

    async def test_the_right_file_put_back_after_a_wrong_one_is_used(self):
        # By mistake the owner copies an older export of the login over the
        # good one. A token file is trusted, so the service is deaf until the
        # owner, told by the status, puts the right file back. That file is
        # what the service had before, and Xiaomi was never asked about it
        # again: it must be used all the same, and must stay whole when a
        # request goes out before the poll has looked at the file.
        host, host_token, good, older = await self.working_host_that_cannot_renew()
        requests = self.cloud.login_requests
        host_token.write_text(older)
        await host.until(
            lambda: "xiaobrain login" in host.speaker.last_error, "the hint"
        )
        with self.assertRaises(Exception):
            await host.speaker.wake()  # the other service's token is old too
        host_token.write_text(good)
        self.assertTrue(await host.speaker.say("能听到吗"))
        self.assertEqual(json.loads(host_token.read_text()), json.loads(good))
        said, events = len(self.cloud.spoken), len(self.cloud.events)
        await host.say_to_speaker("再讲个笑话")
        self.assertEqual(len(self.cloud.spoken), said + 1)
        # The microphone was re-opened too: both services work again.
        self.assertIn("action", [kind for kind, _ in self.cloud.events[events:]])
        self.assertEqual(host.speaker.account.needs_person, "")
        self.assertEqual(host.speaker.last_error, "")
        # One refused renewal for the wrong file, none for the right one.
        self.assertEqual(self.cloud.login_requests, requests + 1)
        # The wrong file once more. Xiaomi has rejected both of its tokens
        # by now, and such a token never replaces one that is held: nothing
        # is taken from it, the service goes on, and the file is brought
        # back in line with the login that works.
        host_token.write_text(older)
        said = len(self.cloud.spoken)
        await host.say_to_speaker("最后讲个笑话")
        self.assertEqual(len(self.cloud.spoken), said + 1)
        self.assertEqual(json.loads(host_token.read_text()), json.loads(good))
        self.assertEqual(self.cloud.login_requests, requests + 1)

    async def test_a_refused_token_put_there_again_gets_another_try(self):
        # One answer that looks like a refusal costs a request to the speaker
        # its token (the upstream client drops it and logs in again), and
        # this host cannot renew. The owner copies the very same file once
        # more: the token in it is fine, and must not be left out as one
        # that Xiaomi has rejected.
        host, host_token, good, _ = await self.working_host_that_cannot_renew()
        key = ("POST", "api2.mina.mi.com", "/remote/ubus")
        real = self.cloud._routes[key]
        odd = [web.HTTPUnauthorized(text="Unauthorized")]

        async def once(request):
            if odd:
                raise odd.pop()
            return await real(request)

        self.cloud._routes[key] = once
        self.assertFalse(await self.speaks(host, "第一句"))
        self.assertNotIn("micoapi", json.loads(host_token.read_text()))
        requests = self.cloud.login_requests
        host_token.write_text(good)
        self.assertTrue(await self.speaks(host, "第二句"))
        said = len(self.cloud.spoken)
        await host.say_to_speaker("再讲个笑话")
        self.assertEqual(len(self.cloud.spoken), said + 1)
        self.assertEqual(json.loads(host_token.read_text()), json.loads(good))
        self.assertEqual(self.cloud.login_requests, requests)

    def odd_401(self) -> None:
        """The next request to the speaker is refused, for no good reason."""
        key = ("POST", "api2.mina.mi.com", "/remote/ubus")
        real, odd = self.cloud._routes[key], [web.HTTPUnauthorized(text="no")]

        async def once(request):
            if odd:
                raise odd.pop()
            return await real(request)

        self.cloud._routes[key] = once

    async def test_the_right_file_wins_over_a_wrong_one_after_an_odd_refusal(self):
        # One odd 401 marks the good token as rejected. Then an older export
        # is copied by mistake, and the right file after it: its token must
        # not lose against the useless one that is held now, nor be written
        # over in the owner's file.
        host, host_token, good, older = await self.working_host_that_cannot_renew()
        self.odd_401()
        self.assertFalse(await self.speaks(host, "第一句"))
        host_token.write_text(older)
        await host.until(
            lambda: "xiaobrain login" in host.speaker.last_error, "the hint"
        )
        host_token.write_text(good)
        await host.until(lambda: not host.speaker.last_error, "hearing again", 8.0)
        self.assertTrue(await self.speaks(host, "第二句"))
        self.assertEqual(json.loads(host_token.read_text()), json.loads(good))

    async def test_the_same_file_put_back_after_it_was_gone_is_used(self):
        host, host_token, good, _ = await self.working_host_that_cannot_renew()
        for gone in (None, good[: len(good) // 2]):
            with self.subTest(gone=gone and "half"):
                host_token.unlink()
                if gone:
                    host_token.write_text(gone)
                self.odd_401()
                self.assertFalse(await self.speaks(host, "第一句"))
                # What is there now is not ours to write.
                self.assertEqual(
                    host_token.read_text() if host_token.exists() else None, gone
                )
                host_token.write_text(good)
                self.assertTrue(await self.speaks(host, "第二句"))
                await host.until(lambda: not host.speaker.last_error, "hearing", 8.0)

    async def test_a_renewal_that_waited_for_the_account_looks_again(self):
        # The poll was refused and waits for a request that is under way.
        # That request takes up the owner's new file: nothing is left to renew.
        host, _, _, _ = await self.working_host_that_cannot_renew()
        account, requests = host.speaker.account, self.cloud.login_requests
        self.assertTrue(await account.login("micoapi", instead_of=("", "older")))
        self.assertEqual(self.cloud.login_requests, requests)
        self.assertEqual(account.needs_person, "")

    async def test_an_incomplete_login_answer_does_not_show_the_pass_token(self):
        async def incomplete(uri, data=None):
            return {"code": 0, "userId": 1, "passToken": "V1:Secret", "nonce": 1}

        host, _, _, _ = await self.working_host_that_cannot_renew()
        with patch.object(host.speaker.account, "_serviceLogin", incomplete):
            self.assertFalse(await host.speaker.account.login("micoapi", fresh=True))
        reason = host.speaker._login_help(Exception("x"))
        self.assertIn("missing 'location'", reason)
        self.assertNotIn("Secret", reason)

    async def speaks(self, host, text: str) -> bool:
        try:
            return await host.speaker.say(text)
        except Exception:
            return False

    async def test_hearing_does_not_wait_for_a_slow_call_to_the_speaker(self):
        # The poll looks at the token file first. That look must not queue
        # behind a request that is under way, or a talk-over is noticed only
        # when the speaker has answered the call.
        server = await self.model_server(FakeAnthropic)
        home = Household(self, self.cloud, server, "claude", self.data)
        await home.start()
        polls = lambda: [k for k, _ in self.cloud.events].count("conversation-poll")
        account = home.speaker.account
        async with account._exclusive():  # a call to the speaker that hangs
            before = polls()
            await asyncio.sleep(0.3)
            during = polls() - before
        self.assertGreater(during, 5)

    async def test_a_changed_owner_of_the_token_file_is_a_change(self):
        # Copied as another user, the file cannot be read; then its owner or
        # mode is corrected, which changes neither its size nor its time.
        store = KeepingTokenStore(str(self.data / "mi.token"))
        self.data.mkdir(parents=True, exist_ok=True)
        token_file = Path(store.token_path)
        token_file.write_text("{}")
        os.chmod(token_file, 0o600)
        before = store.status()
        stamp = token_file.stat()
        os.chmod(token_file, 0o640)
        os.utime(token_file, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        self.assertEqual(token_file.stat().st_mtime_ns, stamp.st_mtime_ns)
        self.assertNotEqual(store.status(), before)

    async def test_a_copied_token_survives_a_request_made_before_it_was_noticed(self):
        # The owner copies the new file and at once presses "Say it on the
        # speaker". That request must use the copied token, not go out with
        # the old one, fail, and cut the new token out of the copied file.
        laptop, host, host_token = await self.blocked_host()
        fresh = await self.log_in_at_home(laptop)
        refused = [kind for kind, _ in self.cloud.events].count("login-failed")
        host_token.write_text((self.data / "mi.token").read_text())
        await host.speaker.say("测试一下")  # before the listener's next look
        self.assertEqual(self.cloud.spoken[-1], "测试一下")
        self.assertEqual(json.loads(host_token.read_text()), fresh)
        await host.say_to_speaker("给我讲个笑话")
        self.assertIn("八进制", self.cloud.spoken[-1])
        self.assertEqual(host.speaker.describe()["last_error"], "")
        self.assertEqual(
            [kind for kind, _ in self.cloud.events].count("login-failed"), refused
        )

    async def test_a_token_copied_to_a_working_host_is_not_overwritten_later(self):
        # The password was changed; the owner logged in again at home and
        # copied the file while the host was still working on its old tokens.
        # When those run out, the host must renew with the new login, not try
        # the old one, fail, and write it back over the new file.
        server = await self.model_server(FakeAnthropic)
        laptop = Household(self, self.cloud, server, "claude", self.data)
        await laptop.start()
        await laptop.speaker.login()
        await laptop.stop()
        host_data = Path(self.tmp.name) / "host"
        host_data.mkdir()
        host_token = host_data / "mi.token"
        host_token.write_text((self.data / "mi.token").read_text())
        host = Household(
            self, self.cloud, server, "claude", host_data, account="", password=""
        )
        await host.start()
        await host.say_to_speaker("给我讲个笑话")
        old = json.loads(host_token.read_text())
        self.cloud.expire_pass_tokens()  # what a changed password does
        new = await self.log_in_at_home(laptop)
        self.assertNotEqual(new["passToken"], old["passToken"])
        host_token.write_text((self.data / "mi.token").read_text())
        await host.say_to_speaker("再讲个笑话")  # still fine, nothing to renew
        self.cloud.expire_service_tokens()
        said = len(self.cloud.spoken)
        await host.say_to_speaker("最后讲个笑话")
        self.assertEqual(len(self.cloud.spoken), said + 1)
        saved = json.loads(host_token.read_text())
        self.assertEqual(saved["passToken"], new["passToken"])
        self.assertEqual(host.speaker.describe()["last_error"], "")
        self.assertNotIn("login-failed", [kind for kind, _ in self.cloud.events])

    async def test_a_missing_or_half_copied_token_file_changes_nothing(self):
        laptop, host, host_token = await self.blocked_host()
        account = host.speaker.account
        held = dict(account.token)
        devices = list(self.cloud.login_device_ids)
        for content in (None, "", '{"deviceId": "half', '{"micoapi": ["a", "b"]}'):
            with self.subTest(content=content):
                if content is None:
                    host_token.unlink()
                else:
                    host_token.write_text(content)
                self.assertFalse(await account.login("micoapi"))
                self.assertTrue(account.needs_person)
                self.assertEqual(account.token, held)
        # Nothing was sent to Xiaomi, and nobody logged in as a new device.
        self.assertEqual(self.cloud.login_device_ids, devices)
        # The real file, when it comes, is still taken up.
        await self.log_in_at_home(laptop)
        host_token.write_text((self.data / "mi.token").read_text())
        await host.say_to_speaker("给我讲个笑话")
        self.assertIn("八进制", self.cloud.spoken[-1])

    async def test_the_login_outlives_its_file(self):
        # The file is deleted, or overwritten with something that is not a
        # login, while the service runs. The login the service has goes on
        # from memory: when its tokens run out it renews with the identity it
        # had, not as a new device (which would need a verification code).
        server = await self.model_server(FakeAnthropic)
        home = Household(self, self.cloud, server, "claude", self.data)
        await home.start()
        await home.say_to_speaker("给我讲个笑话")
        token_file = self.data / "mi.token"
        devices = set(self.cloud.login_device_ids)
        self.assertEqual(len(devices), 1)
        made_up = json.dumps({"micoapi": ["made", "up"]})
        for number, content in enumerate((None, made_up, '{"deviceId": "half')):
            with self.subTest(content=content):
                if content is None:
                    token_file.unlink()
                else:
                    token_file.write_text(content)
                self.cloud.expire_service_tokens()
                said = len(self.cloud.spoken)
                await home.say_to_speaker(f"给我讲个笑话，第{number + 2}个")
                self.assertEqual(len(self.cloud.spoken), said + 1)
                self.assertIn("八进制", self.cloud.spoken[-1])
                self.assertEqual(home.speaker.last_error, "")
                # Renewed as the same device, and without the password.
                self.assertEqual(set(self.cloud.login_device_ids), devices)
                self.assertEqual(self.cloud.password_logins, 1)
                # The renewed login is written, so a restart finds it.
                saved = json.loads(token_file.read_text())
                self.assertEqual(saved["deviceId"], next(iter(devices)))
                self.assertIn("micoapi", saved)

    async def test_a_file_that_is_not_a_login_is_no_login(self):
        # A hand-made file with a service token and no identity. The client
        # would fail on it with a KeyError; the status has to say what to do.
        self.data.mkdir(parents=True, exist_ok=True)
        token_file = self.data / "mi.token"
        made_up = json.dumps({"micoapi": ["made", "up"]})
        token_file.write_text(made_up)
        server = await self.model_server(FakeAnthropic)
        host = Household(
            self, self.cloud, server, "claude", self.data, account="", password=""
        )
        with self.assertLogs("xiaobrain.speaker", "WARNING") as logged:
            with self.assertRaisesRegex(SpeakerError, "xiaobrain login"):
                await host.speaker.start()
        self.assertIn("is not a Xiaomi login", "\n".join(logged.output))
        self.assertEqual(token_file.read_text(), made_up)
        self.assertEqual(self.cloud.password_logins, 0)
        await host.speaker.close()
        # With an account and password the service logs in and replaces it.
        home = Household(self, self.cloud, server, "claude", self.data)
        with self.assertLogs("xiaobrain.speaker", "WARNING"):
            await home.start()
        await home.say_to_speaker("给我讲个笑话")
        self.assertIn("八进制", self.cloud.spoken[-1])
        self.assertIn("passToken", json.loads(token_file.read_text()))

    async def test_after_a_long_gap_old_questions_are_not_answered(self):
        server = await self.model_server(FakeAnthropic)
        home = Household(self, self.cloud, server, "claude", self.data)
        home.speaker.stale_after = 0.2
        await home.start()
        restore = break_network(home.speaker)
        self.cloud.hear("这是断网的时候说的")
        await asyncio.sleep(0.4)
        restore()
        polls = len(self.cloud.events)
        await home.until(lambda: len(self.cloud.events) > polls + 3, "polling again")
        self.assertEqual(server.requests, [])
        await home.say_to_speaker("给我讲个笑话")
        self.assertEqual(len(server.requests), 1)
        self.assertNotIn(
            "断网", json.dumps(server.requests[0].body, ensure_ascii=False)
        )

    async def test_one_failed_service_login_keeps_the_other_token(self):
        server = await self.model_server(FakeAnthropic)
        laptop = Household(self, self.cloud, server, "claude", self.data)
        await laptop.start()
        await laptop.stop()
        # A token as an older export had it: logged in for hearing only.
        token_file = self.data / "mi.token"
        token = json.loads(token_file.read_text())
        token.pop("xiaomiio", None)
        token_file.write_text(json.dumps(token))
        # The host cannot renew (no password, passToken refused from there),
        # but the service token it was given still works.
        self.cloud.expire_pass_tokens()
        host = Household(
            self, self.cloud, server, "claude", self.data, account="", password=""
        )
        await host.start()
        await host.say_to_speaker("给我讲个笑话")
        self.assertIn("八进制", self.cloud.spoken[-1])  # wake-up failed after this
        said = len(self.cloud.spoken)
        await host.say_to_speaker("再讲个笑话")
        self.assertEqual(len(self.cloud.spoken), said + 1)  # still hearing and speaking
        self.assertIn("micoapi", json.loads(token_file.read_text()))

    async def test_claude_failures_are_spoken_not_silent(self):
        server = await self.model_server(FakeAnthropic)
        replies = iter(
            [
                # Thinking used the whole output budget: no text at all.
                {"text": "", "stop_reason": "max_tokens"},
                {
                    "status": 401,
                    "error": {
                        "type": "authentication_error",
                        "message": "invalid x-api-key",
                    },
                },
                "现在好了。",
            ]
        )
        server.reply = lambda body, headers: next(replies)
        self.cloud.native_seconds = 30.0
        home = Household(
            self, self.cloud, server, "claude", self.data, continuous=False
        )
        await home.start()
        await home.say_to_speaker("第一个问题")
        self.assertEqual(
            self.cloud.spoken[-1], "抱歉，我现在联系不上Claude，请稍后再试。"
        )
        self.assertIn("max_tokens", home.engine.last_error)
        await home.say_to_speaker("第二个问题")
        self.assertIn("API key", home.engine.last_error)
        await home.say_to_speaker("第三个问题")
        self.assertEqual(self.cloud.spoken[-1], "现在好了。")
        self.assertEqual(len(self.cloud.spoken), 3)
        self.assertEqual(home.engine.answered, 1)
        # The two unanswered questions were not sent along with the third.
        self.assertEqual(len(user_texts(server.requests[-1].body)), 1)

    async def test_a_reply_a_voice_cannot_say_is_not_passed_off_as_an_answer(self):
        # The model answers with a link only. The built-in answer has been cut
        # off by then, so saying nothing would leave the person in silence
        # while the status counts one more answered question.
        server = await self.model_server(FakeAnthropic)
        unspeakable = ["https://www.mi.com/service/faq", "> ", "……", "😊", "？"]
        replies = iter([*unspeakable, "官网上有，网址是 https://www.mi.com 。"])
        server.reply = lambda body, headers: next(replies)
        self.cloud.native_seconds = 30.0
        home = Household(
            self, self.cloud, server, "claude", self.data, continuous=False
        )
        await home.start()
        for number, _ in enumerate(unspeakable):
            await home.say_to_speaker(f"小米客服的网址是什么{number}")
            self.assertEqual(
                self.cloud.spoken[-1], "抱歉，我现在联系不上Claude，请稍后再试。"
            )
        self.assertEqual(len(self.cloud.spoken), len(unspeakable))
        self.assertEqual(home.engine.answered, 0)
        # The status says what came back, since nothing of it was heard.
        self.assertIn("nothing in it a voice can say: '？'", home.engine.last_error)
        # A link among words is left out and the words are spoken.
        await home.say_to_speaker("到底在哪里")
        self.assertEqual(self.cloud.spoken[-1], "官网上有，网址是 。")
        self.assertEqual(home.engine.answered, 1)
        turns = home.store.recent_turns()
        self.assertEqual(
            [turn.meta.get("unanswered") for turn in turns],
            ["failed"] * len(unspeakable) + [None, None],
        )
        # The log keeps the link, which the admin page can show.
        self.assertIn("https://www.mi.com", turns[-1].text)

    async def test_what_the_built_in_assistant_plays_is_left_alone(self):
        # "小猪佩奇" matches no pattern, but the history shows that the
        # built-in assistant started to play something for it. Pausing that
        # and answering "I cannot play videos" would be the wrong thing.
        server = await self.model_server(FakeAnthropic)
        self.cloud.native_seconds = 30.0
        home = Household(self, self.cloud, server, "claude", self.data)
        await home.start()
        events = len(self.cloud.events)
        before = len(home.store.recent_utterances(100))
        self.cloud.hear("小猪佩奇第三季", "好的，为你播放小猪佩奇", plays=True)
        await home.until(
            lambda: len(home.store.recent_utterances(100)) > before, "hearing it"
        )
        await home.engine.idle()
        await asyncio.sleep(0.2)
        self.assertEqual(home.store.recent_utterances(1)[0]["route"], "native")
        kinds = [kind for kind, _ in self.cloud.events[events:]]
        self.assertNotIn("pause", kinds)
        self.assertNotIn("tts", kinds)
        self.assertTrue(self.cloud.is_playing)
        self.assertEqual(server.requests, [])
        # Asked to tell something, the model does, also when the built-in
        # assistant has answered with a recording: that one is paused.
        events = len(self.cloud.events)
        await home.say_to_speaker("给我讲个笑话", "好的，请听笑话", plays=True)
        self.assertIn("八进制", self.cloud.spoken[-1])
        kinds = [kind for kind, _ in self.cloud.events[events:]]
        self.assertLess(kinds.index("pause"), kinds.index("tts"))
        routes = {u["query"]: u["route"] for u in home.store.recent_utterances(10)}
        self.assertEqual(
            (routes["小猪佩奇第三季"], routes["给我讲个笑话"]), ("native", "model")
        )
        # Right after the joke, "再来一个" asks for another one, even though
        # the built-in assistant took it for a request and started a song.
        asked = len(server.requests)
        await home.say_to_speaker("再来一个", "好的", plays=True)
        self.assertEqual(len(server.requests), asked + 1)
        self.assertIn("再来一个", user_texts(server.requests[-1].body)[-1])
        # Later, with the conversation over, the same words are the speaker's.
        home.engine._more_until = 0.0
        events = len(self.cloud.events)
        await home.say_to_speaker("再来一个", "好的", plays=True)
        await asyncio.sleep(0.2)
        self.assertEqual(len(server.requests), asked + 1)
        kinds = [kind for kind, _ in self.cloud.events[events:]]
        self.assertNotIn("pause", kinds)
        self.assertNotIn("tts", kinds)

    async def test_a_server_that_is_not_the_api_is_explained(self):
        async def portal(request):
            return aiohttp.web.Response(
                text="<html>Please log in</html>", content_type="text/html"
            )

        app = aiohttp.web.Application()
        app.router.add_route("*", "/{tail:.*}", portal)
        runner = aiohttp.web.AppRunner(app)
        await runner.setup()
        self.addAsyncCleanup(runner.cleanup)
        site = aiohttp.web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        for provider in ("claude", "openai"):
            with self.subTest(provider):
                settings = Settings(
                    provider=provider,
                    api_key="k",
                    api_base=f"http://127.0.0.1:{port}",
                    data_dir=str(self.data),
                )
                llm = get_llm(settings)
                self.addAsyncCleanup(llm.close)
                store = Store(":memory:")
                with self.assertRaises(LLMError):
                    await Brain(settings, store, llm).ask("你好")

    async def test_two_speakers_need_a_choice(self):
        self.cloud.add_speaker(name="卧室的小爱", hardware="L05C")
        server = await self.model_server(FakeAnthropic)
        home = Household(self, self.cloud, server, "claude", self.data)
        home.task = asyncio.create_task(home.engine.run())
        await home.until(
            lambda: home.engine.state == "waiting for speaker", "the error"
        )
        self.assertIn("卧室的小爱", home.engine.last_error)
        await home.stop()

        bedroom = Household(
            self, self.cloud, server, "claude", self.data, device_name="卧室"
        )
        await bedroom.start()
        self.assertEqual(bedroom.speaker.hardware, "L05C")
        self.cloud.speakers[1].hear("给我讲个笑话")
        await bedroom.until(lambda: self.cloud.speakers[1].spoken, "the bedroom answer")
        await bedroom.engine.idle()
        # This model is spoken to through a MIoT action, not the ubus call.
        say_actions = [
            a for a in self.cloud.actions if (a["siid"], a["aiid"]) == (5, 3)
        ]
        self.assertTrue(say_actions)
        self.assertEqual(self.cloud.speakers[0].spoken, [])


class RunCommand(unittest.IsolatedAsyncioTestCase):
    """`xiaobrain run` as wired in the CLI, managed through its admin API."""

    async def test_service_with_admin_api(self):
        isolate(self)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cloud = FakeMiCloud()
        await cloud.start()
        self.addAsyncCleanup(cloud.stop)
        server = FakeAnthropic(
            reply=lambda body, headers: (
                "周二和周五早上七点。"
                if "垃圾车每周二" in system_text(body)
                else "我不知道。"
            )
        )
        await server.start()
        self.addAsyncCleanup(server.stop)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        settings = Settings(
            account=cloud.username,
            password=cloud.password,
            api_key="test-key",
            api_base=server.base_url,
            data_dir=tmp.name,
            poll_interval=0.02,
            admin_port=port,
            admin_token="s3cret-token",
        )

        def speaker(settings):
            speaker = XiaomiSpeaker(settings, session=cloud.session())
            speaker.pace = 0.01
            speaker.watch = False
            return speaker

        # Patched for the whole test: the task calls it after this line returns.
        patcher = patch("xiaobrain.cli.make_speaker", speaker)
        patcher.start()
        self.addCleanup(patcher.stop)
        task = asyncio.create_task(cli.cmd_run(settings))
        self.addAsyncCleanup(asyncio.gather, task, return_exceptions=True)
        self.addCleanup(task.cancel)

        base = f"http://127.0.0.1:{port}"
        auth = {"Authorization": "Bearer s3cret-token"}

        async def eventually(check, what):
            for _ in range(500):
                if task.done():
                    task.result()
                if await check():
                    return
                await asyncio.sleep(0.01)
            self.fail(f"timed out waiting for {what}")

        async with aiohttp.ClientSession() as http:

            async def status():
                try:
                    async with http.get(f"{base}/api/status", headers=auth) as r:
                        return (await r.json()) if r.status == 200 else {}
                except aiohttp.ClientError:
                    return {}

            async def listening():
                return ((await status()).get("engine") or {}).get(
                    "state"
                ) == "listening"

            await eventually(listening, "the service to listen")
            async with http.get(f"{base}/healthz") as r:
                self.assertEqual((r.status, await r.json()), (200, {"ok": True}))
            async with http.get(f"{base}/api/status") as r:
                self.assertEqual(r.status, 401)

            async def last_turn():
                async with http.get(f"{base}/api/turns", headers=auth) as r:
                    turns = (await r.json())["turns"]
                return turns[-1] if turns else {}

            async def answered(text):
                turn = await last_turn()
                return turn.get("text") == text and not turn.get("interrupted")

            # Before the upload the model has nothing to go on.
            cloud.hear("垃圾车什么时候来")
            await eventually(lambda: answered("我不知道。"), "the first answer")
            self.assertEqual(cloud.spoken[-1], "我不知道。")

            upload = {"name": "家庭备忘", "text": "垃圾车每周二和周五早上七点来。"}
            async with http.post(
                f"{base}/api/documents", headers=auth, json=upload
            ) as r:
                self.assertEqual(r.status, 200, await r.text())
            said = len(cloud.spoken)
            cloud.hear("那垃圾车到底什么时候来")
            # The answer is logged once it has been spoken to the end.
            await eventually(
                lambda: answered("周二和周五早上七点。"), "the second answer"
            )
            self.assertEqual(cloud.spoken[said:], ["周二和周五早上七点。"])

            async with http.post(
                f"{base}/api/say", headers=auth, json={"text": "测试一下"}
            ) as r:
                self.assertEqual(r.status, 200, await r.text())
            self.assertEqual(cloud.spoken[-1], "测试一下")

            now = await status()
            self.assertEqual(now["speaker"]["speaker"], "小爱音箱Pro")
            self.assertEqual(now["engine"]["answered"], 2)
            self.assertEqual(now["stats"]["documents"], 1)

        # A host stopping the service (SIGTERM cancels the task) shuts down cleanly.
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        self.assertTrue(task.cancelled())
        self.assertTrue((Path(tmp.name) / "mi.token").exists())


class LoginCommand(unittest.IsolatedAsyncioTestCase):
    """The first steps on a personal computer: `login`, `say`, `listen`."""

    async def asyncSetUp(self) -> None:
        isolate(self)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cloud = FakeMiCloud()
        await self.cloud.start()
        self.addAsyncCleanup(self.cloud.stop)

        #: What the person types when asked for a verification code.
        self.code = ""
        self.asked: list[str] = []

        async def typed(method):
            self.asked.append(method)
            return self.code

        def speaker(settings, interactive=False):
            # As the real factory: only `xiaobrain login` can ask for a code.
            speaker = XiaomiSpeaker(
                settings,
                session=self.cloud.session(),
                otp_callback=typed if interactive else None,
            )
            speaker.pace = 0.01
            speaker.watch = False
            return speaker

        patcher = patch("xiaobrain.cli.make_speaker", speaker)
        patcher.start()
        self.addCleanup(patcher.stop)

    def settings(self, **options) -> Settings:
        return Settings(data_dir=self.tmp.name, poll_interval=0.02, **options)

    def code_events(self) -> list[str]:
        return [kind for kind, _ in self.cloud.events if kind.startswith("code")]

    async def test_a_new_device_is_asked_for_a_code_once(self):
        # What a first login usually looks like: the password is right, and
        # Xiaomi texts a code because it has not seen this device before.
        cloud = self.cloud
        cloud.verification_code, self.code = "246810", " 246810\n"
        owner = self.settings(account=cloud.username, password=cloud.password)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            await cli.cmd_login(owner, export=False)
        self.assertIn("Logged in.", out.getvalue())
        self.assertEqual(self.asked, ["Phone"])
        self.assertEqual(
            self.code_events(), ["code-wanted", "code-sent", "code-accepted"]
        )
        token = json.loads((Path(self.tmp.name) / "mi.token").read_text())
        self.assertTrue({"micoapi", "xiaomiio", "passToken"} <= set(token))
        # From then on the device is known: neither logging in again nor an
        # unattended run with the saved token has a code sent.
        with contextlib.redirect_stdout(io.StringIO()):
            await cli.cmd_login(owner, export=False)
        cloud.expire_service_tokens()
        await cli.cmd_say(self.settings(), "你好")
        self.assertEqual(cloud.spoken, ["你好"])
        self.assertEqual((cloud.codes_sent, self.asked), (1, ["Phone"]))

    async def test_a_code_by_email_is_sent_before_it_is_asked_for(self):
        # Seen with the first real account: Xiaomi verifies by email, the
        # client asked for the code, and no email ever came, because the
        # upstream client asks Xiaomi to send text messages only.
        cloud = self.cloud
        cloud.verification_code = self.code = "246810"
        cloud.code_by = "email"
        owner = self.settings(account=cloud.username, password=cloud.password)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            await cli.cmd_login(owner, export=False)
        self.assertIn("Logged in.", out.getvalue())
        self.assertEqual(self.asked, ["Email"])
        self.assertEqual(
            self.code_events(), ["code-wanted", "code-sent", "code-accepted"]
        )

    async def test_an_email_that_is_not_sent_is_said_and_no_code_asked_for(self):
        cloud = self.cloud
        cloud.verification_code = self.code = "246810"
        cloud.code_by = "email"
        owner = self.settings(account=cloud.username, password=cloud.password)
        for refusal, expected in (
            ({"code": 20024, "reason": "用户行为被限制"}, "too many requests"),
            ({"code": 87001}, "picture puzzle"),
            ({"code": 1, "desc": "oops"}, "code 1, oops"),
        ):
            cloud.code_refusal = refusal
            with self.subTest(refusal), self.assertRaises(SpeakerError) as failed:
                await cli.cmd_login(owner, export=False)
            self.assertIn(expected, str(failed.exception))
            self.assertIn("did not send the email", str(failed.exception))
        self.assertEqual(self.asked, [])

    async def test_the_phone_confirmation_page_after_a_code_is_confirmed(self):
        cloud = self.cloud
        cloud.verification_code = self.code = "246810"
        cloud.confirm_phone_page = True
        owner = self.settings(account=cloud.username, password=cloud.password)
        out = io.StringIO()
        # The fake speaks plain HTTP, so the page the client lands on has an
        # http address where the real one has https.
        http = patch(
            "xiaobrain.speaker.xiaomi.ACCOUNT_BASE", "http://account.xiaomi.com"
        )
        with http, contextlib.redirect_stdout(out):
            await cli.cmd_login(owner, export=False)
        self.assertIn("Logged in.", out.getvalue())
        self.assertIn("phone-confirmed", [kind for kind, _ in cloud.events])
        self.assertEqual(cloud.codes_sent, 1)

    async def test_a_mistyped_code_says_so(self):
        cloud = self.cloud
        cloud.verification_code, self.code = "246810", "000000"
        owner = self.settings(account=cloud.username, password=cloud.password)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SpeakerError) as failed:
            await cli.cmd_login(owner, export=False)
        self.assertIn("did not accept the verification code", str(failed.exception))
        self.assertNotIn("Logged in", out.getvalue())
        self.assertFalse((Path(self.tmp.name) / "mi.token").exists())
        # Trying again sends a new code, and the right one gets in.
        self.code = "246810"
        with contextlib.redirect_stdout(out):
            await cli.cmd_login(owner, export=False)
        self.assertIn("Logged in.", out.getvalue())
        self.assertEqual(cloud.codes_sent, 2)

    async def test_an_unattended_host_never_has_a_code_sent(self):
        # A cloud host with the account and password but no saved login is a
        # new device. Nobody is there to read a text message, so none may be
        # sent, however often the service tries.
        cloud = self.cloud
        cloud.verification_code = "246810"
        host = XiaomiSpeaker(
            self.settings(account=cloud.username, password=cloud.password),
            session=cloud.session(),
        )
        for _ in range(3):
            with self.assertRaises(SpeakerError) as failed:
                await host.start()
            self.assertIn("wants a verification code", str(failed.exception))
            self.assertIn("xiaobrain login", str(failed.exception))
        self.assertEqual(self.code_events(), ["code-wanted"])
        self.assertEqual(cloud.codes_sent, 0)

    async def test_login_export_say_and_listen(self):
        cloud = self.cloud
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            await cli.cmd_login(
                self.settings(account=cloud.username, password=cloud.password),
                export=True,
            )
        printed = out.getvalue()
        self.assertIn("小爱音箱Pro: hardware=LX06 mi_did=123456789", printed)
        token_file = Path(self.tmp.name) / "mi.token"
        self.assertEqual(oct(token_file.stat().st_mode & 0o777), "0o600")
        exported = printed.strip().splitlines()[-1]
        self.assertEqual(
            json.loads(base64.b64decode(exported)), json.loads(token_file.read_text())
        )

        # From here on the saved token is enough: no account, no password.
        await cli.cmd_say(self.settings(), "你好，我是 Claude")
        # Nothing a voice can say is not passed off as said.
        with self.assertRaisesRegex(ValueError, "nothing in that for a voice to say"):
            await cli.cmd_say(self.settings(), "……")
        self.assertEqual(cloud.spoken, ["你好，我是 Claude"])

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            listening = asyncio.create_task(cli.cmd_listen(self.settings()))
            for _ in range(500):
                if "Listening" in out.getvalue() and cloud.events[-1][0] == (
                    "conversation-poll"
                ):
                    break
                await asyncio.sleep(0.01)
            cloud.hear("今天星期几", "今天星期五")
            for _ in range(500):
                if "今天星期五" in out.getvalue():
                    break
                await asyncio.sleep(0.01)
            listening.cancel()
            await asyncio.gather(listening, return_exceptions=True)
        self.assertIn("heard: 今天星期几", out.getvalue())
        self.assertIn("built-in answer: 今天星期五", out.getvalue())
        self.assertEqual(cloud.password_logins, 1)

    async def test_wrong_password_is_explained(self):
        with self.assertRaisesRegex(
            SpeakerError, r"rejected the account or password \(code 70016\)"
        ):
            await cli.cmd_login(
                self.settings(account=self.cloud.username, password="wrong"),
                export=False,
            )
        self.assertFalse((Path(self.tmp.name) / "mi.token").exists())

    async def test_login_again_after_the_saved_login_expired(self):
        cloud = self.cloud
        owner = (cloud.username, cloud.password)
        with contextlib.redirect_stdout(io.StringIO()):
            await cli.cmd_login(
                self.settings(account=owner[0], password=owner[1]), export=False
            )
        token = json.loads((Path(self.tmp.name) / "mi.token").read_text())
        # Both services are logged in, so a host needs no login of its own.
        self.assertLessEqual({"micoapi", "xiaomiio", "passToken"}, set(token))

        cloud.expire_service_tokens()
        cloud.expire_pass_tokens()
        out = io.StringIO()
        with (
            contextlib.redirect_stdout(out),
            patch("xiaobrain.cli._ask_credentials", return_value=owner) as asked,
        ):
            # No account or password is configured: only the saved token.
            await cli.cmd_login(self.settings(), export=False)
        asked.assert_called_once()
        self.assertIn("has expired; please log in again", out.getvalue())
        self.assertIn("Logged in.", out.getvalue())
        await cli.cmd_say(self.settings(), "又能说话了")
        self.assertEqual(cloud.spoken, ["又能说话了"])
        # Still the same device in Xiaomi's eyes, and nothing was refused.
        self.assertEqual(len(set(cloud.login_device_ids)), 1)
        self.assertNotIn("login-failed", [kind for kind, _ in cloud.events])

    async def test_an_unreachable_xiaomi_is_not_called_an_expired_login(self):
        cloud = self.cloud
        owner = (cloud.username, cloud.password)
        with contextlib.redirect_stdout(io.StringIO()):
            await cli.cmd_login(
                self.settings(account=owner[0], password=owner[1]), export=False
            )
        token_file = Path(self.tmp.name) / "mi.token"
        saved = token_file.read_text()

        def offline(settings, interactive=False):
            speaker = XiaomiSpeaker(settings, session=cloud.session())
            break_network(speaker)
            return speaker

        with (
            patch("xiaobrain.cli.make_speaker", offline),
            patch("xiaobrain.cli._ask_credentials") as asked,
            self.assertRaisesRegex(SpeakerError, "Could not reach Xiaomi"),
        ):
            await cli.cmd_login(self.settings(), export=False)
        asked.assert_not_called()
        self.assertEqual(token_file.read_text(), saved)

    async def test_no_verification_code_is_requested_unattended(self):
        calls = []

        async def challenged(account, uri, data=None):
            calls.append(uri.split("?")[0])
            if uri.startswith("serviceLoginAuth2"):
                return {"code": 0, "notificationUrl": "/fe/service/identity/authStart"}
            return {
                "code": 70016,
                "qs": "",
                "sid": "micoapi",
                "_sign": "",
                "callback": "",
            }

        async def no_requests(*args, **kwargs):
            raise AssertionError("asked Xiaomi to send a verification code")

        settings = self.settings(account="owner", password="secret")
        speaker = XiaomiSpeaker(settings, session=self.cloud.session())
        with (
            patch.object(miservice.MiAccount, "_serviceLogin", challenged),
            patch.object(self.cloud, "_handle", no_requests),
        ):
            await speaker.connect()
            self.assertFalse(await speaker.account.login("micoapi"))
            self.assertEqual(calls, ["serviceLogin", "serviceLoginAuth2"])
            self.assertIn("verification code", speaker.account.needs_person)
            # It does not try again: every attempt would text the owner a code.
            for _ in range(5):
                self.assertFalse(await speaker.account.login("micoapi"))
            self.assertEqual(len(calls), 2)
            with self.assertRaisesRegex(SpeakerError, "wants a verification code"):
                await speaker.start()
            self.assertEqual(len(calls), 2)


class SpeakingOnARealSpeaker(unittest.IsolatedAsyncioTestCase):
    """What the first evening with a real speaker showed."""

    async def asyncSetUp(self) -> None:
        isolate(self)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cloud = FakeMiCloud()
        await self.cloud.start()
        self.addAsyncCleanup(self.cloud.stop)
        settings = Settings(
            account=self.cloud.username, password=self.cloud.password, data_dir=tmp.name
        )
        self.speaker = XiaomiSpeaker(settings, session=self.cloud.session())
        self.speaker.pace = 0.001
        self.speaker.watch = False
        await self.speaker.start()
        self.real = self.speaker.mina.text_to_speech

    def answers(self, *outcomes):
        """Let the speaker miss calls: "lost", or "late" (it speaks anyway)."""
        todo = list(outcomes)

        async def text_to_speech(device_id, text):
            what = todo.pop(0) if todo else ""
            if what != "lost":
                await self.real(device_id, text)
            if what:
                raise Exception('ubus: {"msg":"远程控制超时","code":3012}')
            return True

        self.speaker.mina.text_to_speech = text_to_speech

    async def test_a_call_the_speaker_missed_is_made_again(self):
        self.answers("lost", "lost")
        await self.speaker.say("你好")
        self.assertEqual(self.cloud.spoken, ["你好"])

    async def test_what_it_heard_after_all_is_not_said_twice(self):
        self.cloud.seconds_per_char = 0.2
        self.answers("late")
        await self.speaker.say("你好你好")
        self.assertEqual(self.cloud.spoken, ["你好你好"])

    async def test_a_call_that_hangs_while_the_text_is_spoken(self):
        # Seen twice with long answers: no reply for 30 s, and the answer was
        # taken for lost although the owner had heard all of it.
        self.cloud.seconds_per_char = 0.2

        async def hangs(device_id, text):
            await self.real(device_id, text)
            await asyncio.sleep(60)

        self.speaker.mina.text_to_speech = hangs
        with patch("xiaobrain.speaker.xiaomi.SPEAK_TIMEOUT", 0.05):
            self.assertTrue(await self.speaker.say("你好你好你好"))
        self.assertEqual(self.cloud.spoken, ["你好你好你好"])

    async def test_the_volume_between_answers(self):
        speaker, box = self.speaker, self.cloud.speakers[0]
        await speaker.hush()
        self.assertEqual(box.volume, 30)  # off by default
        speaker.settings.idle_volume = 5
        await speaker.hush()
        self.assertEqual(box.volume, 5)
        await speaker.say("你好")  # as loud as the owner had it
        self.assertEqual(box.volume, 30)
        await speaker.hush()
        # The service dies here; the next one still knows the owner's volume.
        speaker._volume = None
        await speaker.hush()
        await speaker.unhush()
        self.assertEqual(box.volume, 30)

    def watched(self) -> None:
        """Follow the voice as in a real deployment, twenty times as fast."""
        self.speaker.watch, self.speaker.pace = True, 0.05
        self.cloud.seconds_per_char = 0.05 / 4.5

    LONG = "天空是蓝色的，因为空气把阳光里的蓝光散射到四面八方，我们抬头就看见它。" * 2

    async def test_an_answer_that_was_not_played_is_said_again(self):
        # Seen on a real speaker: Claude's answer was in the log, and the
        # household had heard only the built-in assistant.
        self.watched()
        box = self.cloud.speakers[0]
        await self.speaker.say(self.LONG)  # it tells when it is playing
        self.assertEqual(len(self.cloud.spoken), 1)
        real, calls = self.real, []

        async def cut_short(device_id, text):
            calls.append(text)
            done = await real(device_id, text)
            if len(calls) == 1:
                asyncio.get_running_loop().call_later(0.03, box.stop)
            return done

        self.speaker.mina.text_to_speech = cut_short
        with self.assertLogs("xiaobrain.speaker", "WARNING") as logged:
            self.assertTrue(await self.speaker.say(self.LONG))
        self.assertEqual(len(calls), 2)
        self.assertIn("saying it once more", logged.output[0])

    async def test_an_answer_that_is_never_played_is_not_taken_for_heard(self):
        self.watched()
        await self.speaker.say(self.LONG)
        calls = []

        async def dropped(device_id, text):
            calls.append(text)
            return True

        self.speaker.mina.text_to_speech = dropped
        with self.assertLogs("xiaobrain.speaker", "WARNING"):
            with self.assertRaisesRegex(SpeakerError, "did not read it out"):
                await self.speaker.say(self.LONG)
        self.assertEqual(len(calls), 2)

    async def test_a_speaker_that_does_not_tell_is_not_asked_twice(self):
        self.watched()
        self.cloud.seconds_per_char = 0.0  # it never reports that it talks
        await self.speaker.say(self.LONG)
        self.assertEqual(len(self.cloud.spoken), 1)

    async def test_a_speaker_that_never_answers_is_said_in_one_line(self):
        self.answers("lost", "lost", "lost")
        with self.assertRaisesRegex(SpeakerError, "does not answer Xiaomi's cloud"):
            await self.speaker.say("你好")


class RecoveryTiming(unittest.IsolatedAsyncioTestCase):
    """How long the listener waits, with the values a real deployment uses."""

    async def asyncSetUp(self) -> None:
        isolate(self)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cloud = FakeMiCloud()
        await self.cloud.start()
        self.addAsyncCleanup(self.cloud.stop)
        self.settings = Settings(
            account=self.cloud.username,
            password=self.cloud.password,
            data_dir=self.tmp.name,
        )
        self.speaker = XiaomiSpeaker(self.settings, session=self.cloud.session())
        await self.speaker.start()
        self.sleeps: list[float] = []

        async def record(seconds):
            self.sleeps.append(seconds)

        patcher = patch("xiaobrain.speaker.xiaomi.asyncio.sleep", record)
        patcher.start()
        self.addCleanup(patcher.stop)

    def as_after_a_good_poll(self, speaker):
        speaker._failures = speaker._refusals = 0
        speaker._renew_tried = False

    async def test_waits_for_each_kind_of_failure(self):
        speaker, cloud = self.speaker, self.cloud
        logins = len(cloud.login_device_ids)
        # A network that is down: short, growing waits, capped at 15 s, and no
        # login attempt, because nothing says the login is bad.
        for _ in range(6):
            await speaker._recover(aiohttp.ClientConnectionError("down"))
        self.assertEqual(self.sleeps, [2.0, 4.0, 8.0, 15.0, 15.0, 15.0])
        self.assertEqual(len(cloud.login_device_ids), logins)
        # During a long outage a renewal is tried now and then.
        speaker._failures = RENEW_EVERY - 1
        await speaker._recover(aiohttp.ClientConnectionError("down"))
        self.assertEqual(len(cloud.login_device_ids), logins + 1)

        # A refused token: renewed at once, no wait, once per run of failures.
        self.as_after_a_good_poll(speaker)
        self.sleeps.clear()
        await speaker._recover(LoginRejected("HTTP 401"))
        self.assertEqual(self.sleeps, [])
        self.assertEqual(len(cloud.login_device_ids), logins + 2)
        await speaker._recover(LoginRejected("HTTP 401"))
        self.assertEqual(self.sleeps, [4.0])
        self.assertEqual(len(cloud.login_device_ids), logins + 2)

        # A renewal that got no answer says nothing about the login, so the
        # next refused poll tries again after the ordinary short wait, not at
        # the twentieth failure, minutes later.
        self.as_after_a_good_poll(speaker)
        self.sleeps.clear()
        restore = break_network(speaker)
        with self.assertLogs("xiaobrain.speaker", "WARNING"):
            await speaker._recover(LoginRejected("HTTP 401"))
        restore()
        self.assertEqual(self.sleeps, [2.0])
        self.assertEqual(len(cloud.login_device_ids), logins + 2)
        await speaker._recover(LoginRejected("HTTP 401"))
        self.assertEqual(self.sleeps, [2.0])  # renewed: poll again at once
        self.assertEqual(len(cloud.login_device_ids), logins + 3)

        # A login only a person can fix: a calm minute, and Xiaomi is not
        # asked again. The first refusal alone is not taken for that: on a
        # host that cannot renew, the token it has may be fine and the answer
        # an odd one, so the next poll comes after the ordinary short wait.
        cloud.password = "changed-elsewhere"
        cloud.expire_pass_tokens()
        self.as_after_a_good_poll(speaker)
        self.sleeps.clear()
        events = len(cloud.events)
        for _ in range(3):
            await speaker._recover(LoginRejected("HTTP 401"))
        # (A minute is waited a second at a time, with a look at the token
        # file in between.)
        self.assertEqual(self.sleeps, [2.0] + [1.0] * 120)
        self.assertIn("rejected the account or password", speaker.last_error)
        kinds = [kind for kind, _ in cloud.events[events:]]
        self.assertEqual(kinds, ["login-failed"])
        # What counts is refusals: an error of another kind just before one
        # odd answer does not make it the second.
        self.as_after_a_good_poll(speaker)
        self.sleeps.clear()
        await speaker._recover(SpeakerError("conversation API answered HTTP 502"))
        await speaker._recover(LoginRejected("HTTP 403"))
        self.assertEqual(self.sleeps, [2.0, 4.0])
        self.assertEqual(len(cloud.events), events + 1)

    async def test_token_survives_a_place_it_cannot_be_replaced(self):
        store = KeepingTokenStore(str(Path(self.tmp.name) / "mi.token"))
        token = {"deviceId": "D", "userId": 1, "passToken": "P", "micoapi": ["s", "t"]}
        with patch("xiaobrain.speaker.xiaomi.os.replace", side_effect=OSError("busy")):
            await store.save_token(token)  # a file mounted by itself
        self.assertEqual(await store.load_token(), token)
        with (
            patch("xiaobrain.speaker.xiaomi.os.open", side_effect=OSError("read-only")),
            self.assertLogs("xiaobrain.speaker", "WARNING") as logged,
        ):
            await store.save_token({**token, "micoapi": ["s", "new"]})
            await store.save_token({**token, "micoapi": ["s", "newer"]})
            self.assertEqual(len(logged.records), 1)  # said once, not every time
            # The upstream client reads the file again after every rejected
            # request, so what could not be written is served from memory;
            # otherwise the stale file would come back for good.
            self.assertEqual((await store.load_token())["micoapi"], ["s", "newer"])
            self.assertEqual((await store.on_disk())["micoapi"], ["s", "t"])
            store.rejected = "micoapi"
            await store.save_token()  # Xiaomi rejected that token
            self.assertNotIn("micoapi", await store.load_token())
            self.assertEqual((await store.load_token())["passToken"], "P")
        # Writable again: the file catches up with the next save.
        store.rejected = None
        await store.save_token({**token, "micoapi": ["s", "newest"]})
        self.assertEqual((await store.on_disk())["micoapi"], ["s", "newest"])
        self.assertEqual(await store.load_token(), await store.on_disk())
        # A hand-made file without an identity is not a login. It is never
        # handed to the client, which would fail on it, and it is left alone.
        handmade = KeepingTokenStore(str(Path(self.tmp.name) / "other.token"))
        made_up = json.dumps({"micoapi": ["s", "stale"]})
        Path(handmade.token_path).write_text(made_up)
        with self.assertLogs("xiaobrain.speaker", "WARNING") as logged:
            self.assertIsNone(await handmade.load_token())
            self.assertIsNone(await handmade.load_token())
        self.assertEqual(len(logged.records), 1)
        handmade.rejected = "micoapi"
        await handmade.save_token()
        self.assertEqual(Path(handmade.token_path).read_text(), made_up)

    async def test_a_full_disk_does_not_empty_the_token_file(self):
        # Where the file cannot be replaced it is written in place, which
        # empties it first. With no room left that would end as an empty
        # file: the login that is there stays, and the new one lives on in
        # memory until there is room.
        path = Path(self.tmp.name) / "full" / "mi.token"
        path.parent.mkdir()
        store = KeepingTokenStore(str(path))
        token = {"deviceId": "D", "userId": 1, "passToken": "P", "micoapi": ["s", "t"]}
        await store.save_token(token)
        on_disk = path.read_text()
        full = OSError(errno.ENOSPC, "No space left on device")
        with (
            patch("xiaobrain.speaker.xiaomi.os.replace", side_effect=full),
            self.assertLogs("xiaobrain.speaker", "WARNING"),
        ):
            await store.save_token({**token, "micoapi": ["s", "renewed"]})
        self.assertEqual(path.read_text(), on_disk)
        self.assertEqual((await store.load_token())["micoapi"], ["s", "renewed"])
        self.assertEqual(list(path.parent.glob("*.tmp")), [])

    async def test_the_store_writes_an_older_token_only_over_its_own_file(self):
        path = Path(self.tmp.name) / "copied-over.token"
        store = KeepingTokenStore(str(path))
        ours = {"deviceId": "D", "userId": 1, "passToken": "P", "micoapi": ["s", "t"]}
        await store.save_token(ours)
        theirs = {**ours, "passToken": "copied-here", "micoapi": ["s", "fresh"]}
        path.write_text(json.dumps(theirs))  # the owner copies a login here
        # What a rejected request, or a login that failed, makes the store
        # write must not replace it; the login goes on from memory, with its
        # identity, and the upstream client is not handed the unseen file.
        store.holding, store.rejected = dict(ours), "micoapi"
        await store.save_token()
        self.assertEqual(json.loads(path.read_text()), theirs)
        self.assertEqual(
            await store.load_token(), {"deviceId": "D", "userId": 1, "passToken": "P"}
        )
        store.holding, store.rejected = dict(ours), None
        await store.save_token()  # as the upstream client does when a login fails
        self.assertEqual(json.loads(path.read_text()), theirs)
        self.assertEqual(
            await store.load_token(), {"deviceId": "D", "userId": 1, "passToken": "P"}
        )
        await store.keep(ours)  # the tokens there were, put back
        self.assertEqual(json.loads(path.read_text()), theirs)
        self.assertEqual(await store.load_token(), ours)
        # Until the account has taken the file up, memory is what counts:
        # also when nothing is kept aside, the file is not read as ours.
        store.kept = None
        self.assertEqual(await store.load_token(), store.disk)
        self.assertNotEqual(store.disk, theirs)
        # A login that succeeded is always written.
        renewed = {**ours, "micoapi": ["s", "renewed"]}
        await store.save_token(renewed)
        self.assertEqual(json.loads(path.read_text()), renewed)

    def test_how_a_service_token_comes_to_count_as_dead(self):
        store = KeepingTokenStore(str(Path(self.tmp.name) / "unused.token"))
        token = ("ssecurity", "service-token")
        # The conversation API refusing it once may be an odd answer.
        self.assertFalse(store.refused("micoapi", token))
        self.assertFalse(store.is_dead("micoapi", token))
        # Twice with no good poll in between, and it is dead.
        self.assertTrue(store.refused("micoapi", token))
        self.assertTrue(store.is_dead("micoapi", list(token)))  # as a file holds it
        # A token that works after all is cleared, and starts from nothing.
        store.proven("micoapi", token)
        self.assertFalse(store.is_dead("micoapi", token))
        self.assertFalse(store.refused("micoapi", token))
        store.proven("micoapi", token)
        self.assertFalse(store.refused("micoapi", token))
        # A 401 for a request of the upstream client leaves no doubt.
        self.assertTrue(store.refused("xiaomiio", token, final=True))
        self.assertFalse(store.is_dead("micoapi", ("ssecurity", "another")))

    async def test_a_late_refusal_says_nothing_about_the_token_held_now(self):
        # The poll was sent with one token and refused; by the time that is
        # dealt with, a token file has been taken up, or a request to the
        # speaker has renewed the login.
        speaker = self.speaker
        account, store = speaker.account, speaker.account.token_store
        was = account.held["micoapi"]
        account.token = {**account.held, "micoapi": ("ssecurity", "newer")}
        late = LoginRejected("HTTP 401")
        late.token = ("", was[1])
        logins = len(self.cloud.login_device_ids)
        await speaker._recover(late)
        self.assertEqual(self.sleeps, [])  # polled again at once
        self.assertEqual((speaker._failures, speaker._refusals), (0, 0))
        self.assertEqual(store.doubted.get("micoapi", []), [])
        self.assertEqual(len(self.cloud.login_device_ids), logins)
        # A refusal of the one that is held counts against it.
        self.assertTrue(account.token_refused("micoapi", ("", "newer")))
        self.assertEqual(store.doubted["micoapi"], [["ssecurity", "newer"]])


class CheckCommand(unittest.IsolatedAsyncioTestCase):
    """`xiaobrain check`, the guided self-test for a real speaker."""

    async def asyncSetUp(self) -> None:
        isolate(self)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cloud = FakeMiCloud()
        await self.cloud.start()
        self.addAsyncCleanup(self.cloud.stop)
        self.cloud.seconds_per_char = 0.01
        self.cloud.native_seconds = 30.0
        self.server = FakeAnthropic(
            reply=lambda body, headers: (
                json.dumps(
                    {**MEMORY_UPDATE, "add": ["主人对花生过敏"]}, ensure_ascii=False
                )
                if is_extraction(body)
                else "你好呀。"
            )
        )
        await self.server.start()
        self.addAsyncCleanup(self.server.stop)

    async def check(self, person=None, listen_seconds=5.0, mic="action", **options):
        """``mic``: what opens this speaker's microphone, if anything does."""
        settings = Settings(
            **{
                "account": self.cloud.username,
                "password": self.cloud.password,
                "api_key": "test-key",
                "api_base": self.server.base_url,
                "data_dir": self.tmp.name,
                "poll_interval": 0.02,
                **options,
            }
        )
        speaker = XiaomiSpeaker(settings, session=self.cloud.session())
        speaker.pace = 0.05
        speaker.watch = False
        lines: list[str] = []

        said = iter(person if isinstance(person, list) else [person, None])

        def out(text: str) -> None:
            lines.append(text)
            asked = "Say this to the speaker now" in text or f"tried by {mic})" in text
            if asked and (say := next(said, None)):
                asyncio.get_running_loop().call_later(0.05, say)

        passed = await run_check(
            settings, speaker, lambda: get_llm(settings), out, listen_seconds
        )
        return passed, "\n".join(lines)

    async def test_everything_works(self):
        # The story is answered with a recording, as on a real speaker; the
        # plain question with words only.
        story = "从前有座山，山里有座庙"
        passed, report = await self.check(
            person=[
                lambda: self.cloud.hear("给我讲个故事", story, plays=True),
                lambda: self.cloud.hear("今天星期几", "今天是星期六"),
            ]
        )
        self.assertTrue(passed, report)
        self.assertIn("Result: everything works", report)
        self.assertEqual(report.count("      ok:"), 8, report)
        self.assertIn("using '小爱音箱Pro', model LX06", report)
        self.assertIn("heard '给我讲个故事'", report)
        self.assertIn(
            "answer types: ['TTS', 'AUDIO'], read as: the speaker started to play",
            report,
        )
        self.assertIn(
            "heard '今天星期几', recorded as a spoken answer (answer types: ['TTS'])",
            report,
        )
        self.assertIn("it stopped talking when paused", report)
        self.assertIn(
            "ok: it listened without the wake word (by action): heard '今天星期几'",
            report,
        )
        self.assertEqual([a["aiid"] for a in self.cloud.actions], [3])
        self.assertIn("said '你好呀。'", report)
        self.assertIn("it would remember: ['主人对花生过敏']", report)
        kinds = [kind for kind, _ in self.cloud.events]
        self.assertIn("pause", kinds)
        self.assertIn("action", kinds)
        self.assertEqual(self.cloud.spoken[0][:6], "你好，这是一")

    async def test_the_microphone_is_tried_both_ways(self):
        person = [
            lambda: self.cloud.hear("给我讲个故事", "从前有座山"),
            lambda: self.cloud.hear("今天星期几", "今天是星期六"),
        ]
        for mic, expected in (
            ("command", "Set `wake_via: command` to use it"),
            ("nothing", "nothing was heard without the wake word"),
        ):
            with self.subTest(mic):
                passed, report = await self.check(person=person, mic=mic)
                self.assertTrue(passed, report)
                self.assertIn(expected, report)
                self.assertIn("heard '今天星期几', recorded as a spoken", report)
        await self.check(person=person, mic="command", wake_via="command")

    async def test_a_client_name_xiaomi_has_withdrawn_is_explained(self):
        # Seen on a real speaker: the wake-up was refused with -127 because of
        # the client name in miservice 3.0.1. The current one works (every
        # other test); when Xiaomi withdraws that too, the report says so.
        self.cloud.withdrawn_clients = ("iOS-",)
        passed, report = await self.check(
            person=[lambda: self.cloud.hear("给我讲个故事", "从前有座山")] * 2
        )
        self.assertTrue(passed, report)
        self.assertIn("no longer accepts device commands", report)
        self.assertNotIn("wait_second", report)

    def test_playing_that_is_only_announced_in_words(self):
        # As a real S12A recorded "给我讲个故事", which it answered by playing one.
        def record(kind, text):
            return {"answers": [{"type": kind, kind.lower(): {"text": text}}]}

        played = ("好的，为你播放讲个故事给你听", "为您播放晴天", "好的，给你放首歌")
        for text in played:
            self.assertTrue(_native_action(record("LLM", text)), text)
        for text in (
            "今天是星期六",
            "播放器在桌面上",
            "我可以陪你聊天，也能为你播放音乐",
        ):
            self.assertFalse(_native_action(record("LLM", text)), text)

    async def test_problems_are_named(self):
        # Nobody says anything, and the model key is rejected.
        self.server.reply = {
            "status": 401,
            "error": {"type": "authentication_error", "message": "invalid x-api-key"},
        }
        passed, report = await self.check(listen_seconds=0.3)
        self.assertFalse(passed)
        self.assertIn("FAILED: nothing appeared in the conversation history", report)
        self.assertIn("FAILED: Claude rejected the API key", report)
        self.assertIn("Result: 2 part(s) failed: Hearing, Model reply.", report)
        # The parts that do not depend on those still ran.
        self.assertIn("[5/8] Re-opening the microphone", report)

    async def test_a_speaker_whose_history_reads_differently_is_pointed_out(self):
        # Routing leaves to the speaker what the history shows it playing. On
        # a speaker that records a plain question that way, questions would
        # go unanswered: the check has to say so, with the way out.
        passed, report = await self.check(
            person=[
                lambda: self.cloud.hear("给我讲个故事", "从前有座山", plays=True),
                lambda: self.cloud.hear("今天星期几", "今天是星期六", plays=True),
            ]
        )
        self.assertTrue(passed, report)
        self.assertIn(
            "check: heard '今天星期几'; its record has an audio entry", report
        )
        self.assertIn("set `native_actions: false`", report)
        self.assertIn(
            "Result: nothing failed; look at the notes for: A plain question", report
        )
        # Said only once: the second sentence was never spoken.
        passed, report = await self.check(
            person=lambda: self.cloud.hear("给我讲个故事", "从前有座山")
        )
        self.assertTrue(passed, report)
        self.assertIn("check: nothing was heard this time; not tried", report)

    async def test_without_a_login_it_says_what_to_do(self):
        passed, report = await self.check(account="", password="")
        self.assertFalse(passed)
        self.assertIn("FAILED: No Xiaomi login yet. Run `xiaobrain login`", report)
        self.assertIn("the other steps were skipped", report)


class CommandLine(unittest.IsolatedAsyncioTestCase):
    """The real entry point as a separate process, against a fake model API."""

    async def asyncSetUp(self) -> None:
        isolate(self)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

        def reply(body, headers):
            if is_extraction(body):
                update = {**MEMORY_UPDATE, "add": ["主人喜欢先打招呼"]}
                return json.dumps(update, ensure_ascii=False)
            return "你说的是：" + user_texts(body)[-1].split("] ", 1)[1] + "。"

        self.server = FakeAnthropic(reply=reply)
        await self.server.start()
        self.addAsyncCleanup(self.server.stop)

    async def run_cli(self, *args: str, stdin: str | None = None, **env: str):
        environment = {
            **os.environ,
            # Not the developer's own: an SDK also looks there for a sign-in.
            "HOME": self.tmp.name,
            "XIAOBRAIN_DATA_DIR": self.tmp.name,
            "XIAOBRAIN_API_BASE": self.server.base_url,
            "XIAOBRAIN_API_KEY": "test-key",
            **env,
        }

        def run():
            return subprocess.run(
                [sys.executable, "-m", "xiaobrain", *args],
                env=environment,
                input=stdin,
                capture_output=True,
                text=True,
                timeout=60,
            )

        return await asyncio.to_thread(run)

    async def test_ask_and_log(self):
        asked = await self.run_cli("ask", "你是谁")
        self.assertEqual(asked.returncode, 0, asked.stderr)
        self.assertEqual(asked.stdout.strip(), "你说的是：你是谁。")
        log = await self.run_cli("log")
        self.assertIn("Person: 你是谁", log.stdout)
        self.assertIn("Claude: 你说的是：你是谁。", log.stdout)
        self.assertEqual(self.server.requests[0].body["model"], "claude-opus-5-6")

    async def test_chat_answers_every_line_in_turn(self):
        # Piped or pasted lines arrive faster than answers; none may be lost,
        # and a device command is still left to the speaker.
        chat = await self.run_cli("chat", stdin="你好\n打开客厅的灯\n今天过得怎么样\n")
        self.assertEqual(chat.returncode, 0, chat.stderr)
        answers = [
            line for line in chat.stdout.splitlines() if line.startswith("Claude:")
        ]
        self.assertEqual(
            answers, ["Claude: 你说的是：你好。", "Claude: 你说的是：今天过得怎么样。"]
        )
        self.assertNotIn("HTTP Request", chat.stderr)
        # Leaving ends the conversation, so it is distilled there and then:
        # trying memory in `chat` works without waiting or another command.
        self.assertEqual(
            [is_extraction(request.body) for request in self.server.requests],
            [False, False, True],
        )
        self.assertIn("Saving what was said to memory", chat.stderr)
        self.assertNotIn("Saving", chat.stdout)  # the answers are all that is piped on
        listed = await self.run_cli("memory", "list")
        self.assertIn("主人喜欢先打招呼", listed.stdout)
        # With memory switched off nothing is distilled, and `distill` says why.
        quiet = {"XIAOBRAIN_MEMORY_ENABLED": "false"}
        chat = await self.run_cli("chat", stdin="还在吗\n", **quiet)
        self.assertEqual(chat.returncode, 0, chat.stderr)
        self.assertEqual(len(self.server.requests), 4)
        self.assertNotIn("Saving", chat.stderr)
        distill = await self.run_cli("memory", "distill", **quiet)
        self.assertIn("Memory is switched off", distill.stdout)
        self.assertEqual(len(self.server.requests), 4)
        distill = await self.run_cli("memory", "distill")
        self.assertIn("Distilled 1 conversation(s).", distill.stdout)

    async def test_settings_shows_everything_but_secrets(self):
        shown = await self.run_cli(
            "settings",
            XIAOBRAIN_API_BASE="https://family:hunter2@gateway.example/v1",
            XIAOBRAIN_ADMIN_TOKEN="a-long-admin-token",
            XIAOBRAIN_PERSONA="家里有一只猫。",
            MI_PASS="xiaomi-password",
        )
        self.assertEqual(shown.returncode, 0, shown.stderr)
        lines = dict(line.split(": ", 1) for line in shown.stdout.splitlines())
        self.assertEqual(lines["api_base"], "https://***@gateway.example/v1")
        self.assertEqual(
            (lines["api_key"], lines["admin_token"], lines["password"]),
            ("(set)", "(set)", "(set)"),
        )
        self.assertEqual(
            (lines["persona"], lines["model"]), ("家里有一只猫。", "claude-opus-5-6")
        )
        self.assertIn("built-in patterns", lines["native_patterns"])
        for secret in ("hunter2", "a-long-admin-token", "xiaomi-password", "test-key"):
            self.assertNotIn(secret, shown.stdout + shown.stderr)

    async def test_a_password_in_the_address_stays_out_of_the_log(self):
        # A gateway's address may carry a user name and password, and with
        # --verbose the HTTP client and the SDK log the address of every
        # request. The lines stay; the password does not.
        base = self.server.base_url.replace("://", "://family:hunter2-SECRET@")
        for provider, server_type in (("claude", None), ("openai", FakeOpenAI)):
            with self.subTest(provider):
                if server_type is not None:
                    server = server_type(reply="你好。")
                    await server.start()
                    self.addAsyncCleanup(server.stop)
                    base = server.base_url.replace("://", "://family:hunter2-SECRET@")
                asked = await self.run_cli(
                    "--verbose",
                    "ask",
                    "你是谁",
                    XIAOBRAIN_API_BASE=base,
                    XIAOBRAIN_PROVIDER=provider,
                )
                self.assertEqual(asked.returncode, 0, asked.stderr)
                written = asked.stdout + asked.stderr
                self.assertNotIn("hunter2", written)
                self.assertIn("://***@127.0.0.1", written)
                self.assertIn("HTTP Request: POST", written)

    async def test_an_unusable_admin_token_is_said_and_does_not_stop_anything(self):
        shown = await self.run_cli("settings", XIAOBRAIN_ADMIN_TOKEN="off")
        self.assertEqual(shown.returncode, 0, shown.stderr)
        self.assertIn(
            "admin_token: (not usable, so the admin API is off)", shown.stdout
        )
        checked = await self.run_cli(
            "settings", "--check", XIAOBRAIN_ADMIN_TOKEN="abc123"
        )
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertIn("Note: admin_token is shorter than 8 characters", checked.stderr)
        # What `run` could not start with is an error, in one line.
        for message, env in {
            "Claude needs an API key": {
                "XIAOBRAIN_API_KEY": "",
                "ANTHROPIC_API_KEY": "",
            },
            "XIAOBRAIN_MI_TOKEN is not valid": {
                "XIAOBRAIN_MI_TOKEN": "eyJkZXZpY2VJZCI6"
            },
        }.items():
            with self.subTest(message):
                checked = await self.run_cli("settings", "--check", **env)
                self.assertEqual(checked.returncode, 1)
                self.assertIn(message, checked.stderr)
                self.assertEqual(len(checked.stderr.strip().splitlines()), 1)
                # Without --check the same settings are only shown.
                shown = await self.run_cli("settings", **env)
                self.assertEqual(shown.returncode, 0, shown.stderr)

    async def test_a_password_with_an_at_sign_or_a_space_is_hidden_too(self):
        for password in ("p@ssW0rd", "correct horse staple", "a:b@c", "S3cretPw"):
            with self.subTest(password):
                shown = await self.run_cli(
                    "settings",
                    XIAOBRAIN_API_BASE=f"https://gatewayuser:{password}@gateway.example/v1",
                )
                self.assertEqual(shown.returncode, 0, shown.stderr)
                self.assertIn("api_base: https://***@gateway.example/v1", shown.stdout)
                for part in (
                    "gatewayuser",
                    "ssW0rd",
                    "horse",
                    "staple",
                    "b@c",
                    "S3cret",
                ):
                    self.assertNotIn(part, shown.stdout + shown.stderr)

    async def test_a_database_that_is_not_one_is_named_in_one_line(self):
        (Path(self.tmp.name) / "brain.sqlite3").write_text("this is not a database")
        for command in (("log",), ("ask", "你好"), ("memory", "list")):
            with self.subTest(command):
                done = await self.run_cli(*command)
                self.assertEqual(done.returncode, 1)
                self.assertIn("Error: the database in", done.stderr)
                self.assertEqual(len(done.stderr.strip().splitlines()), 1, done.stderr)

    async def test_an_older_python_is_told_so(self):
        # Before any import that only a newer Python understands.
        script = (
            "import runpy, sys; sys.version_info = (3, 9, 6, 'final', 0); "
            "runpy.run_module('xiaobrain', run_name='__main__')"
        )
        result = await asyncio.to_thread(
            subprocess.run,
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stderr.strip(),
            "xiaobrain needs Python 3.12 or newer; this is Python 3.9.",
        )

    async def test_operator_mistakes_end_in_one_line(self):
        cases = {
            "unknown zone": (
                ("log",),
                {"XIAOBRAIN_TIMEZONE": "Asia/Beijing"},
                "Settings problem: timezone",
            ),
            "bad pattern": (
                ("log",),
                {"XIAOBRAIN_NATIVE_PATTERNS": "^(开灯"},
                "Settings problem: native_patterns",
            ),
            "missing file": (("doc", "add", "/no/such/file.md"), {}, "Error: "),
            "binary file": (
                ("doc", "add", sys.executable),
                {},
                "Only UTF-8 text and PDF",
            ),
        }
        for label, (args, env, message) in cases.items():
            with self.subTest(label):
                result = await self.run_cli(*args, **env)
                self.assertEqual(result.returncode, 1)
                self.assertIn(message, result.stderr)
                self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
