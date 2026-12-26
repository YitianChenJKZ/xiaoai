"""The fake Xiaomi cloud, exercised by the real, unpatched ``miservice`` client.

Other tests trust ``FakeMiCloud`` to behave like Xiaomi's services. These tests
earn that trust the only way possible offline: the real client code logs in,
signs requests and parses answers against it, over real HTTP on 127.0.0.1.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import tempfile
import unittest
from base64 import b64encode
from pathlib import Path
from typing import Any
from urllib.parse import quote

from miservice import MiAccount, MiIOService, MiNAService, miio_command
from yarl import URL

from fakes.micloud import FakeMiCloud, UnknownHost, miio_signature

ACCOUNT = "https://account.xiaomi.com/pass/"
DEVICES = "https://api2.mina.mi.com/admin/v2/device_list?master=0"
CONVERSATION = (
    "https://userprofile.mina.mi.com/device_profile/v2/conversation"
    "?source=dialogu&hardware={hardware}&timestamp={timestamp}&limit={limit}"
)
FAR_FUTURE_MS = 10**13


def account_json(text: str) -> dict[str, Any]:
    """Parse an answer of the account site, which must carry its marker."""
    assert text.startswith("&&&START&&&"), text
    return json.loads(text.removeprefix("&&&START&&&"))


def client_sign(login: dict[str, Any]) -> str:
    """The proof of a login that the token hand-over (STS) asks for."""
    secret = f"nonce={login['nonce']}&{login['ssecurity']}".encode()
    return b64encode(hashlib.sha1(secret).digest()).decode()


class CloudCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.cloud = FakeMiCloud(username="owner@example.com", password="open sesame")
        self.cloud.withdrawn_clients = ()  # the bare upstream client is used here
        await self.cloud.start()
        self.addAsyncCleanup(self.cloud.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.token_path = Path(tmp.name) / "mi.token"
        self.session = self.cloud.session()
        self.account = self.new_account(self.session)
        self.mina = MiNAService(self.account)
        self.miio = MiIOService(self.account)
        self.speaker = self.cloud.speakers[0]
        self.device_id = self.speaker.device_id

    def new_account(self, session: Any = None, **wrong: str) -> MiAccount:
        """A client on the shared token file; by default with a session of its own."""
        login = {"username": self.cloud.username, "password": self.cloud.password}
        login |= {"session": session or self.cloud.session(), **wrong}
        return MiAccount(token_store=str(self.token_path), **login)

    def saved_token(self) -> dict[str, Any]:
        return json.loads(self.token_path.read_text())

    def details(self, kind: str) -> list[Any]:
        return [detail for event, detail in self.cloud.events if event == kind]

    async def status(self) -> int:
        return (await self.mina.player_get_status(self.device_id))["status"]

    async def get(self, url: str, session: Any = None, **kwargs: Any) -> int:
        async with (session or self.session).get(url, **kwargs) as response:
            return response.status


class AccountTests(CloudCase):
    async def test_first_request_logs_in_with_the_password(self) -> None:
        devices = await self.mina.device_list()

        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0]["deviceID"], "fake-device-id")
        self.assertEqual(devices[0]["miotDID"], "123456789")
        self.assertEqual(devices[0]["hardware"], "LX06")
        self.assertEqual(devices[0]["name"], "小爱音箱Pro")
        logged_in = [("login-password", "micoapi"), ("device-list", "mina")]
        self.assertEqual(self.cloud.events, logged_in)
        self.assertEqual(self.cloud.password_logins, 1)
        self.assertEqual(self.cloud.passtoken_logins, 0)
        # The client persisted what the cloud handed out.
        saved = self.saved_token()
        self.assertEqual(saved["userId"], self.cloud.user_id)
        self.assertTrue(saved["passToken"].startswith("V1:"))
        self.assertEqual(len(saved["micoapi"]), 2)  # ssecurity, serviceToken
        self.assertEqual(saved["micoapi"], list(self.account.token["micoapi"]))
        self.assertNotIn("xiaomiio", saved)
        self.assertEqual(self.cloud.login_device_ids, [saved["deviceId"]])

    async def test_second_service_logs_in_with_the_pass_token(self) -> None:
        await self.mina.device_list()
        await self.miio.device_list()

        self.assertEqual(self.cloud.password_logins, 1)
        self.assertEqual(self.cloud.passtoken_logins, 1)
        self.assertEqual(self.details("login-passtoken"), ["xiaomiio"])
        saved = self.saved_token()
        self.assertNotEqual(saved["micoapi"][1], saved["xiaomiio"][1])
        self.assertNotEqual(saved["micoapi"][0], saved["xiaomiio"][0])
        self.assertEqual(self.cloud.login_device_ids, [saved["deviceId"]] * 2)

    async def test_new_account_reuses_the_token_file(self) -> None:
        await self.mina.device_list()
        await self.miio.device_list()
        self.cloud.events.clear()

        restarted = self.new_account()
        self.assertEqual(len(await MiNAService(restarted).device_list()), 1)
        self.assertEqual(len(await MiIOService(restarted).device_list()), 1)

        only_requests = [("device-list", "mina"), ("device-list", "miio")]
        self.assertEqual(self.cloud.events, only_requests)
        self.assertEqual(self.cloud.password_logins, 1)
        self.assertEqual(self.cloud.passtoken_logins, 1)

    async def test_expired_service_token_costs_one_passtoken_login(self) -> None:
        await self.mina.device_list()
        old_token = self.saved_token()["micoapi"][1]
        self.cloud.expire_service_tokens()
        self.cloud.events.clear()

        with self.assertLogs("miservice", "WARNING") as logs:
            devices = await self.mina.device_list()

        self.assertEqual(len(devices), 1)
        self.assertIn("relogin", logs.output[0])
        renewed = [
            ("unauthorized", "/admin/v2/device_list"),
            ("login-passtoken", "micoapi"),
            ("device-list", "mina"),
        ]
        self.assertEqual(self.cloud.events, renewed)
        self.assertEqual(self.cloud.password_logins, 1)
        self.assertEqual(self.cloud.passtoken_logins, 1)
        self.assertNotEqual(self.saved_token()["micoapi"][1], old_token)
        # The new token is good: nothing more to renew.
        await self.mina.device_list()
        self.assertEqual(self.cloud.passtoken_logins, 1)
        # The upstream client came back as another device, which is what makes
        # the real Xiaomi ask for a verification code.
        first_id, second_id = self.cloud.login_device_ids
        self.assertNotEqual(first_id, second_id)
        self.assertEqual(second_id, self.saved_token()["deviceId"])

    async def test_pass_token_login_rides_on_the_session_cookies(self) -> None:
        # The upstream client forgets its whole token when a request is refused.
        # What still gets it back in without the password is the login cookie the
        # account site left in the HTTP session, as the real site does.
        await self.mina.device_list()
        cookies = {c.key: c["domain"] for c in self.session.cookie_jar}
        self.assertEqual(cookies["passToken"], "account.xiaomi.com")
        self.assertEqual(cookies["userId"], "account.xiaomi.com")

        # A new process has the token file but not those cookies.
        self.cloud.expire_service_tokens()
        with self.assertLogs("miservice", "WARNING"):
            await MiNAService(self.new_account()).device_list()
        self.assertEqual(self.cloud.password_logins, 2)
        self.assertEqual(self.cloud.passtoken_logins, 0)

    async def test_expired_pass_token_needs_the_password_again(self) -> None:
        await self.mina.device_list()
        self.cloud.expire_pass_tokens()
        await self.mina.device_list()  # the serviceToken itself is still good
        self.assertEqual(self.cloud.password_logins, 1)

        self.cloud.expire_service_tokens()
        with self.assertLogs("miservice", "WARNING"):
            await self.mina.device_list()
        self.assertEqual(self.cloud.password_logins, 2)
        self.assertEqual(self.cloud.passtoken_logins, 0)

    async def test_wrong_user_or_password_is_refused(self) -> None:
        for wrong in ({"password": "guess"}, {"username": "thief@example.com"}):
            with self.subTest(wrong=wrong):
                mina = MiNAService(self.new_account(**wrong))
                with self.assertLogs("miservice", "ERROR"):
                    with self.assertRaisesRegex(Exception, "Login failed"):
                        await mina.device_list()

        self.assertEqual(self.cloud.events, [("login-failed", "micoapi")] * 2)
        self.assertEqual(self.cloud.password_logins, 0)
        self.assertFalse(self.token_path.exists())

    async def login_by_hand(self, **forged: str) -> dict[str, Any]:
        """Log in to micoapi request by request, up to the token hand-over."""
        cookies = {"sdkVersion": "3.9", "deviceId": "0123456789ABCDEF"}
        url = ACCOUNT + "serviceLogin?sid=micoapi&_json=true"
        async with self.session.get(url, cookies=cookies) as response:
            login = account_json(await response.text())
        if login["code"] == 0:  # the session's cookies were enough
            return login
        self.assertEqual(login["callback"], "https://api2.mina.mi.com/sts")
        form = {key: login[key] for key in ("qs", "sid", "_sign", "callback")}
        form |= {"_json": "true", "user": self.cloud.username}
        form["hash"] = hashlib.md5(self.cloud.password.encode()).hexdigest().upper()
        url = ACCOUNT + "serviceLoginAuth2"
        async with self.session.post(url, data=form | forged, cookies=cookies) as r:
            return account_json(await r.text())

    async def test_service_token_takes_proof_of_the_login(self) -> None:
        refused = await self.login_by_hand(_sign="forged")
        self.assertEqual(refused["code"], 70016)
        self.assertNotIn("location", refused)

        login = await self.login_by_hand()
        self.assertEqual((login["code"], login["userId"]), (0, self.cloud.user_id))
        self.assertIsInstance(login["nonce"], int)
        url = login["location"] + "&clientSign=" + quote("not the proof")
        async with self.session.get(url) as response:
            self.assertEqual(response.status, 401)
            self.assertNotIn("serviceToken", response.cookies)

        # The right proof, but at the door of the other service.
        login = await self.login_by_hand()
        url = login["location"] + "&clientSign=" + quote(client_sign(login))
        other_door = url.replace("api2.mina.mi.com", "sts.api.io.mi.com")
        self.assertEqual(await self.get(other_door), 401)

        login = await self.login_by_hand()
        url = login["location"] + "&clientSign=" + quote(client_sign(login))
        async with self.session.get(url) as response:
            self.assertEqual(response.status, 200)
            service_token = response.cookies["serviceToken"].value
        cookies = {"userId": login["userId"], "serviceToken": service_token}
        self.assertEqual(await self.get(DEVICES, cookies=cookies), 200)
        self.assertEqual(self.cloud.password_logins, 1)
        self.assertEqual(self.cloud.passtoken_logins, 2)


class SpeakerTests(CloudCase):
    async def test_text_to_speech_plays_until_paused(self) -> None:
        self.assertFalse(self.cloud.is_playing)
        self.cloud.seconds_per_char = 10.0
        self.assertEqual(self.cloud.speak_seconds("你好，世界"), 50.0)

        self.assertTrue(await self.mina.text_to_speech(self.device_id, "你好，世界"))
        self.assertEqual(self.cloud.spoken, ["你好，世界"])
        self.assertTrue(self.cloud.is_playing)
        self.assertEqual(await self.status(), 1)

        self.assertTrue(await self.mina.player_pause(self.device_id))
        self.assertFalse(self.cloud.is_playing)
        self.assertNotEqual(await self.status(), 1)

        after_login = [
            ("tts", "你好，世界"),
            ("status", self.device_id),
            ("pause", self.device_id),
            ("status", self.device_id),
        ]
        self.assertEqual(self.cloud.events[1:], after_login)

    async def test_speech_ends_by_itself(self) -> None:
        await self.mina.text_to_speech(self.device_id, "不占时间")
        self.assertEqual(await self.status(), 0)  # seconds_per_char is 0 by default

        self.cloud.seconds_per_char = 0.1
        await self.mina.text_to_speech(self.device_id, "你好")
        self.assertEqual(await self.status(), 1)
        await asyncio.sleep(0.25)
        self.assertEqual(await self.status(), 0)
        self.assertEqual(self.cloud.spoken, ["不占时间", "你好"])

    async def test_stop_resume_and_volume(self) -> None:
        self.cloud.seconds_per_char = 10.0
        await self.mina.text_to_speech(self.device_id, "很长的一段话")
        self.assertTrue(await self.mina.player_stop(self.device_id))
        self.assertEqual(await self.status(), 0)
        self.assertTrue(await self.mina.player_play(self.device_id))
        self.assertEqual(await self.status(), 0)  # nothing to resume after a stop

        await self.mina.text_to_speech(self.device_id, "很长的一段话")
        await self.mina.player_pause(self.device_id)
        self.assertEqual(await self.status(), 2)
        await self.mina.player_play(self.device_id)
        self.assertEqual(await self.status(), 1)

        self.assertTrue(await self.mina.player_set_volume(self.device_id, 42))
        status = await self.mina.player_get_status(self.device_id)
        self.assertEqual((status["volume"], self.speaker.volume), (42, 42))
        self.assertEqual(self.details("stop"), [self.device_id])
        self.assertEqual(self.details("play"), [self.device_id] * 2)
        self.assertEqual(self.details("volume"), [42])

    async def test_hear_starts_the_native_answer(self) -> None:
        self.cloud.native_seconds = 30.0
        self.cloud.hear("今天天气怎么样", "今天晴，气温二十度")
        self.assertTrue(self.cloud.is_playing)
        self.assertEqual(await self.status(), 1)
        await self.mina.player_pause(self.device_id)
        self.assertFalse(self.cloud.is_playing)

        self.cloud.hear("嗯", answer="")  # nothing to say, nothing to play
        self.assertFalse(self.cloud.is_playing)
        self.assertEqual(self.cloud.spoken, [])
        self.assertEqual(self.details("heard"), ["今天天气怎么样", "嗯"])

    async def test_play_url_by_either_api(self) -> None:
        bedroom = self.cloud.add_speaker(name="卧室的小爱", hardware="L05B")
        self.cloud.media_seconds = 30.0
        song = "https://media.example/song.mp3"
        story = "https://media.example/story.mp3"

        self.assertTrue(await self.mina.play_by_url(self.device_id, song))
        # The client knows that this model needs player_play_music instead.
        self.assertTrue(await self.mina.play_by_url(bedroom.device_id, story))

        self.assertEqual(self.speaker.played, [song])
        self.assertEqual(bedroom.played, [story])
        self.assertTrue(self.speaker.is_playing and bedroom.is_playing)
        self.assertEqual(self.details("play-url"), [song, story])

    async def test_second_speaker_is_told_apart(self) -> None:
        bedroom = self.cloud.add_speaker(name="卧室的小爱", hardware="L05C")
        devices = await self.mina.device_list()
        both = [("小爱音箱Pro", "LX06"), ("卧室的小爱", "L05C")]
        self.assertEqual([(d["name"], d["hardware"]) for d in devices], both)
        self.assertEqual(len({d["deviceID"] for d in devices}), 2)
        self.assertEqual(len({d["miotDID"] for d in devices}), 2)

        await self.mina.text_to_speech(bedroom.device_id, "晚安")
        self.assertEqual(bedroom.spoken, ["晚安"])
        self.assertEqual(self.cloud.spoken, [])

        with self.assertRaisesRegex(Exception, "no-such-device"):
            await self.mina.text_to_speech("no-such-device", "喂")


class MiIOTests(CloudCase):
    async def test_action_is_recorded_and_say_text_speaks(self) -> None:
        did = self.speaker.did
        self.assertEqual(await self.miio.miot_action(did, (5, 1), ["你好"]), 0)
        # The form the command line and xiaogpt use: "<siid>-<aiid> <text>".
        self.assertEqual(await miio_command(self.miio, did, "5-1 再说一遍"), 0)

        actions = [
            {"did": did, "siid": 5, "aiid": 1, "in": ["你好"]},
            {"did": did, "siid": 5, "aiid": 1, "in": ["再说一遍"]},
        ]
        self.assertEqual(self.cloud.actions, actions)
        self.assertEqual(self.cloud.spoken, ["你好", "再说一遍"])
        kinds = [kind for kind, _ in self.cloud.events[-4:]]
        self.assertEqual(kinds, ["action", "tts", "action", "tts"])
        self.assertEqual(self.details("action"), ["5-1", "5-1"])

    async def test_run_text_action_is_heard_not_spoken(self) -> None:
        code = await self.miio.miot_action(self.speaker.did, (5, 5), ["小爱同学", 0])

        self.assertEqual(code, 0)
        self.assertEqual(self.cloud.spoken, [])
        self.assertEqual(self.cloud.actions[-1]["in"], ["小爱同学", 0])
        tail = [("action", "5-5"), ("heard", "小爱同学")]
        self.assertEqual(self.cloud.events[-2:], tail)
        self.assertEqual(self.speaker.records[-1]["query"], "小爱同学")
        self.assertEqual(self.speaker.records[-1]["answers"], [])
        self.assertFalse(self.cloud.is_playing)

    async def test_other_models_use_other_actions(self) -> None:
        bedroom = self.cloud.add_speaker(hardware="L05C")
        self.assertEqual((bedroom.say_action, bedroom.run_action), ((5, 3), (5, 4)))

        await self.miio.miot_action(bedroom.did, (5, 1), ["这个型号不认这个动作"])
        await self.miio.miot_action(bedroom.did, (5, 3), ["晚安"])

        self.assertEqual(bedroom.spoken, ["晚安"])
        self.assertEqual(len(self.cloud.actions), 2)

    async def test_action_on_an_unknown_device_fails(self) -> None:
        self.assertNotEqual(await self.miio.miot_action("42", (5, 1), ["喂"]), 0)
        self.assertEqual(self.cloud.spoken, [])
        self.assertEqual(self.cloud.actions[-1]["did"], "42")

    async def test_device_list_in_any_region(self) -> None:
        devices = await self.miio.device_list()

        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0]["did"], self.speaker.did)
        self.assertEqual(devices[0]["name"], "小爱音箱Pro")
        self.assertEqual(devices[0]["model"], "xiaomi.wifispeaker.lx06")
        self.assertEqual(len(devices[0]["token"]), 32)
        self.assertEqual(await MiIOService(self.account, "de").device_list(), devices)
        self.assertEqual(self.cloud.password_logins + self.cloud.passtoken_logins, 1)

    async def test_signature_is_checked(self) -> None:
        await self.miio.device_list()
        ssecurity, service_token = self.account.token["xiaomiio"]
        cookies = {"userId": str(self.cloud.user_id), "serviceToken": service_token}
        uri = "/home/device_list"
        form = MiIOService.sign_data(uri, {"getVirtualModel": False}, ssecurity)
        # The fake and the real client agree on how a request is signed.
        signature = miio_signature(uri, ssecurity, form["_nonce"], form["data"])
        self.assertEqual(signature, form["signature"])

        url = "https://api.io.mi.com/app" + uri
        async with self.session.post(url, data=form, cookies=cookies) as response:
            self.assertEqual((await response.json())["code"], 0)
        tampered = form | {"data": json.dumps({"getVirtualModel": True})}
        for bad in (tampered, form | {"_nonce": "x"}, form | {"signature": ""}):
            async with self.session.post(url, data=bad, cookies=cookies) as response:
                answer = await response.json()
                self.assertEqual(answer["message"], "invalid signature")
        # A token of the speaker service is no good here.
        await self.mina.device_list()
        cookies["serviceToken"] = self.account.token["micoapi"][1]
        async with self.session.post(url, data=form, cookies=cookies) as response:
            self.assertEqual(response.status, 401)


class ConversationTests(CloudCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        await self.mina.device_list()  # log in
        token = self.account.token
        self.cookies = {
            "deviceId": self.device_id,
            "serviceToken": token["micoapi"][1],
            "userId": str(token["userId"]),
        }

    async def poll(self, **query: Any) -> list[dict[str, Any]]:
        query = {"hardware": "LX06", "timestamp": FAR_FUTURE_MS, "limit": 2} | query
        url = CONVERSATION.format(**query)
        async with self.session.get(url, cookies=self.cookies) as response:
            self.assertEqual(response.status, 200)
            payload = await response.json()  # sent as application/json
        self.assertEqual((payload["code"], payload["message"]), (0, "Success"))
        self.assertIsInstance(payload["data"], str)  # JSON inside JSON
        inner = json.loads(payload["data"])
        self.assertEqual(inner["bitSet"], [0, 1, 1])
        self.assertIsInstance(inner["nextEndTime"], int)
        return inner["records"]

    async def test_records_come_newest_first(self) -> None:
        self.assertEqual(await self.poll(), [])
        first = self.cloud.hear("今天天气怎么样", "今天晴")
        second = self.cloud.hear("讲个笑话", "好的")
        third = self.cloud.hear("讲个故事")
        self.assertLess(first["time"], second["time"])
        self.assertLess(second["time"], third["time"])
        self.assertTrue(third["answers"][0]["tts"]["text"])  # a default answer

        records = await self.poll()

        self.assertEqual([r["query"] for r in records], ["讲个故事", "讲个笑话"])
        self.assertEqual(records[1], second)
        answer = {"bitSet": [0, 1, 1, 1], "type": "TTS"}
        answer["tts"] = {"bitSet": [0, 1], "text": "好的"}
        expected = {
            "bitSet": [0, 1, 1, 1, 1],
            "answers": [answer],
            "time": second["time"],
            "query": "讲个笑话",
            "requestId": second["requestId"],
        }
        self.assertEqual(second, expected)
        self.assertRegex(second["requestId"], r"^[0-9a-f]{32}$")
        self.assertEqual(len(await self.poll(limit=1)), 1)
        self.assertEqual(len(await self.poll(limit=5)), 3)
        self.assertEqual(self.cloud.events[-1], ("conversation-poll", self.device_id))

    async def test_timestamp_and_hardware_select_the_records(self) -> None:
        new = self.cloud.hear("刚刚说的")
        old = self.cloud.hear("很久以前说的", ts_ms=1_700_000_000_000)
        self.assertEqual(old["time"], 1_700_000_000_000)

        records = await self.poll(timestamp=new["time"] - 1)
        self.assertEqual([r["query"] for r in records], ["很久以前说的"])
        records = await self.poll(timestamp=new["time"])
        self.assertEqual([r["query"] for r in records], ["刚刚说的", "很久以前说的"])
        self.assertEqual(await self.poll(hardware="L05B"), [])

    async def test_each_speaker_has_its_own_history(self) -> None:
        bedroom = self.cloud.add_speaker(name="卧室的小爱", hardware="L05C")
        self.cloud.hear("客厅说的")
        bedroom.hear("卧室说的")

        self.assertEqual([r["query"] for r in await self.poll()], ["客厅说的"])
        self.cookies["deviceId"] = bedroom.device_id
        records = await self.poll(hardware="L05C")
        self.assertEqual([r["query"] for r in records], ["卧室说的"])

    async def test_bad_cookies_get_401_and_no_json(self) -> None:
        self.cloud.hear("讲个笑话")
        await self.miio.device_list()
        url = CONVERSATION.format(hardware="LX06", timestamp=FAR_FUTURE_MS, limit=2)
        good = self.cookies
        other_service = self.account.token["xiaomiio"][1]
        bad = {
            "stale serviceToken": good | {"serviceToken": "stale"},
            "token of another service": good | {"serviceToken": other_service},
            "wrong userId": good | {"userId": "1"},
            "deviceId is not a speaker": good | {"deviceId": self.speaker.did},
            "no deviceId": {k: v for k, v in good.items() if k != "deviceId"},
            "no cookies": {},
        }
        for case, cookies in bad.items():
            with self.subTest(case):
                async with self.session.get(url, cookies=cookies) as response:
                    self.assertEqual(response.status, 401)
                    with self.assertRaises(ValueError):
                        json.loads(await response.text())
        path = "/device_profile/v2/conversation"
        self.assertEqual(self.details("unauthorized"), [path] * len(bad))

        self.assertEqual(await self.get(url, cookies=good), 200)
        self.cloud.expire_service_tokens()
        self.assertEqual(await self.get(url, cookies=good), 401)


class SessionTests(CloudCase):
    async def test_unknown_host_raises(self) -> None:
        urls = {
            "example.com": "https://example.com/pass/serviceLogin",
            "miot-spec.org": "https://miot-spec.org/miot-spec-v2/instances",
            "127.0.0.1": f"http://127.0.0.1:{self.cloud.port}/pass/serviceLogin",
        }
        for host, url in urls.items():
            with self.subTest(host):
                with self.assertRaisesRegex(UnknownHost, host):
                    await self.session.get(url)
                with self.assertRaisesRegex(UnknownHost, host):
                    async with self.account.request(url, "POST", data={"a": "b"}):
                        pass
        self.assertEqual(self.cloud.events, [])

    async def test_urls_keep_their_host_and_path(self) -> None:
        url = ACCOUNT + "serviceLogin?sid=xiaomiio&_json=true"
        async with self.session.get(url) as response:
            # Only the scheme differs: the fake speaks plain HTTP.
            self.assertEqual(str(response.url), url.replace("https:", "http:"))
            login = account_json(await response.text())
        self.assertEqual((login["code"], login["sid"]), (70016, "xiaomiio"))
        self.assertEqual(login["callback"], "https://sts.api.io.mi.com/sts")

    async def test_cookies_arrive_however_they_are_sent(self) -> None:
        await self.mina.device_list()
        user_id, service_token = self.cloud.user_id, self.account.token["micoapi"][1]
        self.assertRegex(service_token, "[+/=]")  # like a real one, it needs quoting
        cookies = {"userId": str(user_id), "serviceToken": service_token}
        poll = CONVERSATION.format(hardware="LX06", timestamp=0, limit=2)

        # With the request, the number as the client got it.
        with_request = cookies | {"userId": user_id}
        self.assertEqual(await self.get(DEVICES, cookies=with_request), 200)
        # As a ready-made header, unquoted: what miservice's urllib client sends.
        header = f"userId={user_id}; serviceToken={service_token}"
        self.assertEqual(await self.get(DEVICES, headers={"Cookie": header}), 200)
        # From the session's cookie jar, for every host.
        shared = self.cloud.session()
        shared.cookie_jar.update_cookies(cookies | {"deviceId": self.device_id})
        self.assertEqual(await self.get(DEVICES, shared), 200)
        self.assertEqual(await self.get(poll, shared), 200)
        # From the jar for one host: sent there, and not leaked to another.
        scoped = self.cloud.session()
        scoped.cookie_jar.update_cookies(cookies, URL("https://api2.mina.mi.com"))
        self.assertEqual(await self.get(DEVICES, scoped), 200)
        self.assertEqual(await self.get(poll, scoped), 401)

    async def test_paths_belong_to_their_host(self) -> None:
        self.assertEqual(await self.get("https://api2.mina.mi.com/nothing/here"), 404)
        # The account site has no speaker list, whatever the cookies.
        await self.mina.device_list()
        cookies = {"userId": self.cloud.user_id}
        cookies["serviceToken"] = self.account.token["micoapi"][1]
        url = DEVICES.replace("api2.mina.mi.com", "account.xiaomi.com")
        self.assertEqual(await self.get(url, cookies=cookies), 404)
        self.assertEqual(await self.get(DEVICES, cookies=cookies), 200)

    async def test_requests_without_a_login_are_refused(self) -> None:
        async with self.session.get(DEVICES, cookies={"userId": "1"}) as response:
            self.assertEqual(response.status, 401)
            with self.assertRaises(ValueError):
                json.loads(await response.text())
        self.assertEqual(self.cloud.events, [("unauthorized", "/admin/v2/device_list")])

    async def test_context_manager_owns_its_sessions(self) -> None:
        devices = [{"hardware": "S12"}, {"name": "书房"}]
        async with FakeMiCloud(devices=devices) as cloud:
            session = cloud.session()
            account = MiAccount(session, cloud.username, cloud.password, None)
            listed = await MiNAService(account).device_list()
            self.assertEqual([d["hardware"] for d in listed], ["S12", "LX06"])
            self.assertEqual(listed[1]["name"], "书房")
        self.assertTrue(session.closed)
        with self.assertRaisesRegex(RuntimeError, "start"):
            cloud.session()


if __name__ == "__main__":
    unittest.main()
