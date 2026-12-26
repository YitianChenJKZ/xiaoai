"""Random evenings for the whole service, against the stand-in Xiaomi cloud and
model APIs. Opt-in, because it takes minutes and its timing is random:

    XIAOBRAIN_SOAK=1 pdm run python -m unittest discover -s tests -p 'test_xiaobrain_soak.py'

Each evening is a seeded sequence of questions, talk-overs, device commands,
refusals, model errors, replies with nothing to say, things the speaker plays by
itself, expired tokens and network blips. After every step and at the end the things that must always hold are
checked. ``XIAOBRAIN_SOAK_SEEDS`` and ``XIAOBRAIN_SOAK_STEPS`` set its length.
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

from fakes.llm import FakeAnthropic, FakeOpenAI
from fakes.micloud import FakeMiCloud
from test_xiaobrain_e2e import Household, break_network, is_extraction, isolate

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
                        home.engine._follow_up_until = 0.0  # a while later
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


if __name__ == "__main__":
    unittest.main()
