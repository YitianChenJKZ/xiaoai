"""Random evenings for the whole service, against the stand-in Xiaomi cloud and
model APIs. Opt-in, because it takes minutes and its timing is random:

    XIAOBRAIN_SOAK=1 pdm run python -m unittest discover -s tests -p 'test_xiaobrain_soak.py'

Each evening is a seeded sequence of questions, talk-overs, device commands,
refusals, model errors, replies with nothing to say, things the speaker plays by
itself, expired tokens and network blips. After every step and at the end the things that must always hold are
checked. ``XIAOBRAIN_SOAK_SEEDS`` and ``XIAOBRAIN_SOAK_STEPS`` set its length.

`LoginHistories` does the same for the Xiaomi login alone: seeded histories of
service tokens running out, the saved login being voided, odd answers, and
token files copied whole, half, by hand or by mistake, on hosts that can and
cannot renew a login. ``XIAOBRAIN_SOAK_HISTORIES`` sets how many (default 150).
Run it after any change to the token handling in ``speaker/xiaomi.py``: every
rule there was once broken in a way only such a history showed.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import tempfile
import unittest
from pathlib import Path

from aiohttp import web
from fakes.llm import FakeAnthropic, FakeOpenAI
from fakes.micloud import ACCOUNT, FakeMiCloud
from test_xiaobrain_e2e import (
    Household,
    break_network,
    is_extraction,
    isolate,
    script_history,
)

from xiaobrain.config import Settings
from xiaobrain.speaker.xiaomi import XiaomiSpeaker, _is_login

QUESTIONS = [
    "给我讲个笑话",
    "今天星期几",
    "记住我周五看牙医",
    "为什么天是蓝的",
    "帮我想个周末计划",
    "你是谁",
    "再来一个",
    "讲讲三国",
    "一加一等于几",
    "what is the capital of France",
]
COMMANDS = ["打开客厅的灯", "下一首", "今天天气怎么样", "音量调到五十", "暂停"]
#: Wording no pattern knows, for which the built-in assistant starts to play
#: something: a bare title, or words that follow a song as well as a joke.
PLAYS = [
    "小猪佩奇第三季",
    "晴天",
    "周杰伦",
    "来点好听的",
    "再来一个",
    "换一个",
    "下一个",
]
ANSWERS = [
    "好的。",
    "今天是星期五。祝你周末愉快！",
    "为什么程序员分不清万圣节和圣诞节？因为八进制的三十一等于十进制的二十五！",
    "步骤如下：\n1. 先烧水\n2. 再下面",
    "The capital of France is Paris.",
]
ACTIONS = {
    "ask": 15,
    "talk over": 3,
    "command": 3,
    "play": 3,
    "expire tokens": 1,
    "network blip": 1,
    "idle": 2,
    "distill": 1,
}
OUTCOMES = {"ok": 10, "refuse": 2, "error": 2, "empty": 1, "link": 1, "slow": 2}


def pick(rng: random.Random, weighted: dict[str, int]) -> str:
    return rng.choices(list(weighted), weights=list(weighted.values()))[0]


@unittest.skipUnless(os.environ.get("XIAOBRAIN_SOAK"), "set XIAOBRAIN_SOAK=1 to run")
class Evenings(unittest.IsolatedAsyncioTestCase):
    async def evening(self, provider: str, seed: int, steps: int) -> list[str]:
        rng = random.Random(seed)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cloud = FakeMiCloud()
        await cloud.start()
        self.addAsyncCleanup(cloud.stop)
        cloud.seconds_per_char = 0.002
        outcome = {"next": "ok"}

        def reply(body, headers):
            if is_extraction(body):
                fact = f"事实{len(server.requests)}"
                update = {
                    "summary": "聊了一些事。",
                    "add": [fact],
                    "update": [],
                    "remove": [],
                }
                return json.dumps(update, ensure_ascii=False)
            kind, outcome["next"] = outcome["next"], "ok"
            if kind == "refuse" and provider == "claude":
                return {
                    "text": rng.choice(["", "让我想想。"]),
                    "stop_reason": "refusal",
                    "stop_details": {"type": "refusal", "category": "cyber"},
                }
            if kind == "refuse":
                return {"refusal": "I can't help with that."}
            if kind == "error":
                status = 529 if provider == "claude" else 500
                return {"status": status, "headers": {"x-should-retry": "false"}}
            if kind == "empty":
                return ""
            if kind == "link":
                return "https://www.mi.com/service"
            if kind == "slow":
                return {"text": "这个回答来得很慢。" * 3, "delay": 0.05}
            return rng.choice(ANSWERS)

        server = (FakeAnthropic if provider == "claude" else FakeOpenAI)(reply=reply)
        await server.start()
        self.addAsyncCleanup(server.stop)
        home = Household(
            self,
            cloud,
            server,
            provider,
            Path(tmp.name),
            continuous=True,
            session_idle_minutes=0.002,
            reply_timeout=2.0,
        )
        home.speaker.stale_after = 5.0
        await home.start()
        problems: list[str] = []
        for step in range(steps):
            action = pick(rng, ACTIONS)
            try:
                if action == "ask":
                    outcome["next"] = pick(rng, OUTCOMES)
                    await home.say_to_speaker(rng.choice(QUESTIONS))
                elif action == "talk over":
                    outcome["next"] = "slow"
                    cloud.hear(rng.choice(QUESTIONS))
                    await asyncio.sleep(rng.uniform(0.02, 0.15))
                    outcome["next"] = rng.choice(["ok", "refuse", "ok"])
                    await home.say_to_speaker(rng.choice(QUESTIONS))
                elif action == "command":
                    await home.say_to_speaker(rng.choice(COMMANDS))
                elif action == "play":
                    # Right after an answer this is a follow-up for the model;
                    # otherwise what the speaker plays must be left alone.
                    said, events = rng.choice(PLAYS), len(cloud.events)
                    if rng.random() < 0.6:
                        home.engine._more_until = 0.0  # a while later
                    await home.say_to_speaker(said, "好的", plays=True)
                    logged = home.store.recent_utterances(5)
                    route = [u["route"] for u in logged if u["query"] == said][-1]
                    acted = {kind for kind, _ in cloud.events[events:]}
                    if route == "native" and acted & {"pause", "tts"}:
                        problems.append(
                            f"step {step}: {said!r} was left to the "
                            f"speaker and still {sorted(acted)}"
                        )
                    if route == "ignore":
                        problems.append(f"step {step}: {said!r} was ignored")
                elif action == "expire tokens":
                    cloud.expire_service_tokens()
                elif action == "network blip":
                    restore = break_network(home.speaker)
                    await asyncio.sleep(rng.uniform(0.05, 0.2))
                    restore()
                elif action == "idle":
                    await asyncio.sleep(rng.uniform(0.1, 0.3))
                elif action == "distill":
                    await home.brain.distill(force=True)
            except AssertionError as error:
                problems.append(f"step {step} ({action}): {error}")
            if home.task.done():
                problems.append(f"step {step}: the service stopped")
                break
            await home.engine.idle()
            if home.brain._answering:
                problems.append(f"step {step}: an answer is still counted as running")
        await home.engine.idle()

        for number, request in enumerate(server.requests):
            if is_extraction(request.body):
                continue
            items = request.body.get("messages") or request.body.get("input")
            roles = [item["role"] for item in items]
            alternating = all(a != b for a, b in zip(roles, roles[1:]))
            if (roles[0], roles[-1]) != ("user", "user") or not alternating:
                problems.append(f"request {number}: roles {roles}")
            if any(not str(item["content"]).strip() for item in items):
                problems.append(f"request {number}: an empty message")
        memories = [memory.text for memory in home.store.memories()]
        if len(memories) != len(set(memories)):
            problems.append("a memory was saved twice")
        token = json.loads((Path(tmp.name) / "mi.token").read_text())
        if not all(key in token for key in ("deviceId", "userId", "passToken")):
            problems.append(f"the token lost its identity: {sorted(token)}")
        if cloud.password_logins != 1:
            problems.append(f"{cloud.password_logins} password logins instead of 1")
        await home.stop()
        return problems

    async def test_random_evenings(self):
        isolate(self)
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        seeds = int(os.environ.get("XIAOBRAIN_SOAK_SEEDS", "4"))
        steps = int(os.environ.get("XIAOBRAIN_SOAK_STEPS", "60"))
        for provider in ("claude", "openai"):
            for seed in range(seeds):
                with self.subTest(provider=provider, seed=seed):
                    self.assertEqual(await self.evening(provider, seed, steps), [])


#: What can happen to a host's login, and how often.
LOGIN_EVENTS = {
    "hear": 3,
    "say": 3,
    "wake": 3,
    "micoapi runs out": 2,
    "xiaomiio runs out": 2,
    "all service tokens run out": 1,
    "saved login voided": 2,
    "odd answers": 4,
    "new login copied": 2,
    "older file copied": 2,
    "same file copied again": 1,
    "file deleted": 1,
    "hand-made file": 1,
    "half-copied file": 1,
}


@unittest.skipUnless(os.environ.get("XIAOBRAIN_SOAK"), "set XIAOBRAIN_SOAK=1 to run")
class LoginHistories(unittest.IsolatedAsyncioTestCase):
    """What must hold for a host's Xiaomi login, whatever happens to it.

    After every step:

    * Xiaomi is never asked for a login as a device other than the ones the
      owner logged in with;
    * a host whose login needs a person does not ask again, unless another
      token file has arrived since;
    * a host that can renew its login (it has the password, or sits where
      Xiaomi renews the saved login) hears, speaks and wakes the speaker;
    * a login the owner put in the file stays there, and no service token of
      it that Xiaomi still accepts goes missing from the file unless the host
      has renewed it;
    * when the hearing token of that login is one Xiaomi accepts, the host
      hears.

    And at the end, once the owner puts a fresh, complete login there, the
    host hears, speaks and re-opens the microphone.
    """

    async def history(self, seed: int) -> tuple[list[str], list[str]]:
        cloud = FakeMiCloud()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                return await self.lived(random.Random(seed), cloud, Path(tmp))
            finally:
                await cloud.stop()

    async def lived(self, rng, cloud, tmp: Path) -> tuple[list[str], list[str]]:
        home, there = tmp / "home", tmp / "host"
        there.mkdir()
        asked: list[tuple[str, str]] = []  # who asked for a login, as which device
        handle = cloud._handle

        async def noting(request):
            if request.url.host == ACCOUNT:
                who = request.headers.get("X-Who", "home")
                asked.append((who, request.cookies.get("deviceId", "?")))
            return await handle(request)

        cloud._handle = noting  # before start(), which routes to it
        await cloud.start()
        told: list[str] = []
        problems: list[str] = []
        devices: set[str] = set()
        exports: list[str] = []
        #: The service tokens of every login made at home, as a file holds them.
        owners_tokens: dict[str, list] = {"micoapi": [], "xiaomiio": []}

        async def log_in_at_home() -> dict:
            """`xiaobrain login` on the owner's computer: both services."""
            settings = Settings(
                account=cloud.username, password=cloud.password, data_dir=str(home)
            )
            speaker = XiaomiSpeaker(settings, session=cloud.session())
            await speaker.connect()
            assert await speaker.login(), "the login at home failed"
            text = (home / "mi.token").read_text()
            exports.append(text)
            token = json.loads(text)
            devices.add(token["deviceId"])
            for service, tokens in owners_tokens.items():
                tokens.append(token[service])
            return token

        token_file = there / "mi.token"
        #: The last thing the owner put in the file, when it was a login.
        put_there: dict | None = None

        def put(text: str) -> None:
            nonlocal put_there
            if rng.random() < 0.5:
                token_file.write_text(text)  # in place, as cp and scp do
            else:
                incoming = there / "incoming"
                incoming.write_text(text)
                os.replace(incoming, token_file)  # as rsync and docker cp do
            try:
                put_there = json.loads(text)
            except ValueError:
                put_there = None
            if not _is_login(put_there):
                put_there = None

        def delete() -> None:
            nonlocal put_there
            token_file.unlink(missing_ok=True)
            put_there = None

        async def copy_new_login() -> dict:
            token = await log_in_at_home()
            put(exports[-1])
            return token

        await log_in_at_home()
        put(exports[-1])
        network = rng.choice(["", "datacentre"])  # one Xiaomi renews nothing from
        password = rng.choice(["", cloud.password, "wrong-password"])
        if network:
            cloud.distrusted_networks.add(network)
        told.append(f"network {network or 'like home'}, password {password or 'none'}")
        settings = Settings(
            account=cloud.username if password else "",
            password=password,
            data_dir=str(there),
            poll_interval=0.01,
        )
        headers = {"X-Who": "host"} | ({"X-Network": network} if network else {})
        host = XiaomiSpeaker(settings, session=cloud.session(headers=headers))
        host.pace = host.backoff = 0.0
        host.watch = False
        await host.start()

        async def hears(text: str = "") -> bool:
            text = text or f"问题{rng.random()}"
            cloud.hear(text, answer="")

            async def listening() -> bool:
                while (await host.listen()).text != text:
                    pass
                return True

            try:
                return await asyncio.wait_for(listening(), 0.5)
            except TimeoutError:
                return False

        async def works(call) -> bool:
            try:
                await call()
            except Exception:
                return False
            return True

        def accepted(token: dict | None, service: str) -> bool:
            """Whether Xiaomi takes this login's token for ``service``."""
            pair = (token or {}).get(service)
            grant = pair and cloud._grants.get((str(token["userId"]), pair[1]))
            return bool(grant) and grant[0] == service

        def run_out(service: str) -> None:
            # By age: no token for this service that exists now outlives it.
            for key, grant in list(cloud._grants.items()):
                if grant[0] == service:
                    del cloud._grants[key]

        def can_renew() -> bool:
            if password == cloud.password:
                return True
            login = put_there or host.account.held or {}
            saved = (str(login.get("userId")), login.get("passToken"))
            return not network and saved in cloud._logins

        last_put = exports[-1]

        def put_again() -> None:
            put(last_put)

        def odd_answers() -> None:
            # A hiccup of the conversation API: the next poll or two get an
            # answer that looks like a refusal, or is none at all.
            kinds = (
                lambda: web.Response(status=403, text="Forbidden"),
                lambda: web.Response(
                    text="<html>busy</html>", content_type="text/html"
                ),
                lambda: web.Response(status=502),
            )
            script_history(
                cloud, *(rng.choice(kinds)() for _ in range(rng.randint(1, 2)))
            )

        actions = {
            "hear": hears,
            "say": lambda: works(lambda: host.say("你好")),
            "wake": lambda: works(host.wake),
            "micoapi runs out": lambda: run_out("micoapi"),
            "xiaomiio runs out": lambda: run_out("xiaomiio"),
            "all service tokens run out": cloud.expire_service_tokens,
            "saved login voided": cloud.expire_pass_tokens,
            "odd answers": odd_answers,
            "new login copied": copy_new_login,
            "older file copied": lambda: put(rng.choice(exports)),
            "same file copied again": put_again,
            "file deleted": delete,
            "hand-made file": lambda: put('{"micoapi": ["made", "up"]}'),
            "half-copied file": lambda: put(exports[-1][: len(exports[-1]) // 2]),
        }
        uses_the_login = ("hear", "say", "wake")
        #: A file has arrived that the host has had no occasion to look at.
        unseen_file = False

        def host_asked() -> int:
            return sum(who == "host" for who, _ in asked)

        async def step(name: str) -> None:
            nonlocal unseen_file, last_put
            blocked = bool(host.account.needs_person) and not unseen_file
            able = can_renew() and name in uses_the_login
            asked_before = host_asked()
            outcome = actions[name]()
            if asyncio.iscoroutine(outcome):
                outcome = await outcome
            told.append(f"{name}: {outcome}" if isinstance(outcome, bool) else name)
            if name in uses_the_login:
                unseen_file = False
            elif name == "same file copied again":
                pass  # nothing in it that the host has not seen
            elif name.endswith(("copied", "file")):
                unseen_file = True
                last_put = token_file.read_text() if put_there else last_put
            if blocked and host_asked() > asked_before:
                problems.append("asked Xiaomi again while only a person could help")
            if able and outcome is False:
                problems.append(f"cannot {name}, although it can renew its login")
            if strangers := sorted({device for _, device in asked} - devices):
                problems.append(f"asked Xiaomi as another device: {strangers}")
            if put_there is None:
                return
            try:
                in_file = json.loads(token_file.read_text())
            except (OSError, ValueError):
                in_file = None
            if not _is_login(in_file):
                problems.append("the login the owner put there is gone from the file")
                return
            own = password == cloud.password  # such a host can log in by itself
            if not own and in_file["passToken"] != put_there["passToken"]:
                problems.append("another login is in the file than the owner put there")
            for service in ("micoapi", "xiaomiio"):
                # Not when the host has renewed that token by itself since.
                kept = in_file.get(service)
                own = kept is not None and kept not in owners_tokens[service]
                missing = accepted(put_there, service) and not accepted(
                    in_file, service
                )
                if missing and not own:
                    problems.append(f"a {service} token that works went missing")
            if accepted(put_there, "micoapi") and rng.random() < 0.3:
                unseen_file = False
                if not await hears():
                    problems.append(
                        "deaf, though the owner's file has a token that works"
                    )

        assert await hears("基线") or await hears("开始"), "the host never heard"
        for _ in range(rng.randint(2, 10)):
            await step(pick(rng, LOGIN_EVENTS))
            if problems:
                return problems, told
        await step("new login copied")
        told.append("THE OWNER HAS PUT A NEW LOGIN THERE")
        for name in rng.sample(uses_the_login, 3):
            await step(name)
        # Once more: by now everything has had its chance to settle.
        problems += [
            f"cannot {name}" for name in uses_the_login if not await actions[name]()
        ]
        return problems, told

    async def test_random_login_histories(self):
        isolate(self)
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        for seed in range(int(os.environ.get("XIAOBRAIN_SOAK_HISTORIES", "150"))):
            with self.subTest(seed=seed):
                problems, told = await self.history(seed)
                self.assertEqual(problems, [], "\n".join(told))


if __name__ == "__main__":
    unittest.main()
