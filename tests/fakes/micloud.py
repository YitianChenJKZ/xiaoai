"""An in-process stand-in for the Xiaomi cloud.

It speaks enough of four real services for the unpatched ``miservice`` client
and xiaobrain's speaker gateway to run against it over real HTTP:

* ``account.xiaomi.com``: password login, passToken login, and the hand-over
  (STS) that turns a login into a ``serviceToken`` for one service;
* ``api2.mina.mi.com`` (MiNA): the speaker list, and the ubus calls that make a
  speaker talk, play, pause and report whether it is playing;
* ``api.io.mi.com`` (MiIO): signed requests for MIoT actions and the device list;
* ``userprofile.mina.mi.com``: the conversation history that xiaobrain polls.

A test takes its HTTP session from ``cloud.session()``. That session delivers
requests for those hosts to a server on 127.0.0.1 and refuses any other host,
so nothing can reach the internet. ``cloud.hear()`` plays the person talking to
the speaker; ``spoken``, ``actions`` and ``events`` show what the code under
test made the cloud do::

    async with FakeMiCloud() as cloud:
        account = MiAccount(cloud.session(), cloud.username, cloud.password, path)
        await MiNAService(account).text_to_speech("fake-device-id", "你好")
        assert cloud.spoken == ["你好"]

``events`` lists what happened, in order, as ``(kind, detail)`` pairs. The kinds
and their details: ``login-password``, ``login-passtoken`` and ``login-failed``
(the sid); ``unauthorized`` (path of a request refused with HTTP 401);
``device-list`` (``"mina"`` or ``"miio"``); ``tts`` (the text, whether it came
by ubus or by MIoT action); ``status``, ``pause``, ``stop``, ``play`` and
``conversation-poll`` (the deviceID); ``volume`` (the level); ``play-url`` (the
URL); ``action`` (``"siid-aiid"``, the rest is in ``actions``); and ``heard``
(the query of ``hear()`` or of a run-text action).

Whatever the real client depends on (logins, signatures, the shapes it parses)
is pinned down by ``tests/test_fake_micloud.py``. The rest could not be checked
against a real speaker and follows what xiaogpt and similar projects report: a
paused speaker has status 2, a run-text action shows up in the conversation
history, a poll that names another hardware model finds no records, and the
ubus text-to-speech call speaks on every model (LX04, X10A, L05B and L05C are
said to ignore it).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import socket
import time
import warnings
from base64 import b64decode, b64encode
from typing import Any, Self

import aiohttp
from aiohttp import web
from aiohttp.abc import AbstractResolver, ResolveResult
from yarl import URL

ACCOUNT = "account.xiaomi.com"
MINA = "api2.mina.mi.com"
MIIO = "api.io.mi.com"
MIIO_STS = "sts.api.io.mi.com"
PROFILE = "userprofile.mina.mi.com"
#: Where the account site sends a client to collect the token of each service.
STS_HOSTS = {"micoapi": MINA, "xiaomiio": MIIO_STS}

#: MIoT actions as (siid, aiid) by speaker model: say a text aloud, and run a
#: text as if it had been spoken. Models not listed use ``DEFAULT_ACTIONS``.
MODEL_ACTIONS = {
    "LX04": ((5, 1), (5, 4)),
    "L05B": ((5, 3), (5, 4)),
    "L05C": ((5, 3), (5, 4)),
    **dict.fromkeys(("L17A", "X08E", "L15A", "X6A", "X10A"), ((7, 3), (7, 4))),
}
DEFAULT_ACTIONS = ((5, 1), (5, 5))
#: Result code of an action on a device the cloud cannot reach.
DEVICE_OFFLINE = -704042011
NATIVE_ANSWER = "这个问题我还在学习"
LOGIN_FAILED = {"code": 70016, "desc": "登录验证失败"}
UBUS_OK = "Msg has been successfully proxy to the ubus."


class UnknownHost(AssertionError):
    """A request was aimed at a host this fake does not stand in for."""


def site_of(host: str | None) -> str | None:
    """The service a host name belongs to, or ``None`` for any other host."""
    host = (host or "").lower()
    if host in (ACCOUNT, MINA, PROFILE, MIIO_STS):
        return host
    # MiIO has one server per region: de.api.io.mi.com, sg.api.io.mi.com ...
    return MIIO if host == MIIO or host.endswith("." + MIIO) else None


def miio_signature(uri: str, ssecurity: str, nonce: str, data: str) -> str:
    """The signature a MiIO request must carry for ``data`` sent to ``uri``."""
    signed_nonce = hashlib.sha256(b64decode(ssecurity) + b64decode(nonce)).digest()
    message = "&".join([uri, b64encode(signed_nonce).decode(), nonce, "data=" + data])
    digest = hmac.new(signed_nonce, message.encode(), hashlib.sha256).digest()
    return b64encode(digest).decode()


def _token() -> str:
    """A random secret shaped like Xiaomi's: base64, which a cookie must quote."""
    return b64encode(secrets.token_bytes(32)).decode()


def _account_json(body: dict[str, Any]) -> web.Response:
    """The account site puts a marker in front of every JSON answer."""
    return web.Response(text="&&&START&&&" + json.dumps(body))


class FakeSpeaker:
    """One speaker on the account: what it heard and what it was made to do."""

    def __init__(self, cloud: FakeMiCloud, info: dict[str, Any]) -> None:
        self.cloud = cloud
        #: Its entry in the MiNA device list. The ids below are read from it once.
        self.info = info
        self.device_id: str = info["deviceID"]
        self.did = str(info["miotDID"])
        self.hardware: str = info["hardware"]
        model = "xiaomi.wifispeaker." + self.hardware.lower()
        #: Its entry in the MiIO device list.
        self.miio = {"did": self.did, "name": info["name"], "model": model}
        self.miio["token"] = secrets.token_hex(16)
        actions = MODEL_ACTIONS.get(self.hardware, DEFAULT_ACTIONS)
        #: MIoT action (siid, aiid) that says a text, and the one that runs a text.
        self.say_action, self.run_action = actions
        self.spoken: list[str] = []
        #: URLs it was told to play.
        self.played: list[str] = []
        #: Conversation history, oldest first.
        self.records: list[dict[str, Any]] = []
        self.volume = 30
        self.paused = False
        self._until = self._left = 0.0

    @property
    def is_playing(self) -> bool:
        return time.monotonic() < self._until

    @property
    def status(self) -> int:
        """What ``player_get_play_status`` reports: 1 playing, 2 paused, 0 idle."""
        return 1 if self.is_playing else 2 if self.paused else 0

    def hear(
        self,
        query: str,
        answer: str = NATIVE_ANSWER,
        ts_ms: int | None = None,
        plays: bool = False,
    ) -> dict[str, Any]:
        """Someone said ``query`` to this speaker, and its own assistant answers.

        Adds the conversation record (returned) and leaves the speaker playing
        ``answer`` for ``cloud.native_seconds``; with an empty ``answer`` it stays
        silent. Without ``ts_ms`` the record is stamped now, and always later
        than the newest record so far. With ``plays`` the assistant also starts
        to play something, which the record shows as a second, audio answer.
        """
        if ts_ms is None:
            newest = self.records[-1]["time"] if self.records else 0
            ts_ms = max(int(time.time() * 1000), newest + 1)
        tts = {"type": "TTS", "tts": {"bitSet": [0, 1], "text": answer}}
        answers = [{"bitSet": [0, 1, 1, 1], **tts}] if answer else []
        if plays:
            audio = {"type": "AUDIO", "audio": {"audioInfoList": [{"title": query}]}}
            answers.append({"bitSet": [0, 1, 1, 1], **audio})
        record = {"bitSet": [0, 1, 1, 1, 1], "answers": answers, "time": ts_ms}
        record |= {"query": query, "requestId": secrets.token_hex(16)}
        self.records.append(record)
        self.records.sort(key=lambda r: r["time"])
        self.cloud.events.append(("heard", query))
        if answer:
            self.play(self.cloud.native_seconds)
        return record

    def say(self, text: str) -> None:
        """What a text-to-speech request makes the speaker do."""
        self.spoken.append(text)
        self.cloud.events.append(("tts", text))
        self.play(self.cloud.speak_seconds(text))

    def play(self, seconds: float) -> None:
        """Start something that lasts ``seconds``, replacing what was playing."""
        self.paused, self._until = False, time.monotonic() + seconds

    def pause(self) -> None:
        """Go quiet, remembering what was left so that ``resume`` can go on."""
        if self.is_playing:
            self.paused, self._left = True, self._until - time.monotonic()
        self._until = 0.0

    def stop(self) -> None:
        self.paused, self._until = False, 0.0

    def resume(self) -> None:
        if self.paused:
            self.play(self._left)


class FakeMiCloud:
    """The Xiaomi account of one household, with its speakers."""

    def __init__(
        self,
        username: str = "owner@example.com",
        password: str = "not-a-real-password",
        devices: list[dict[str, Any]] | None = None,
    ) -> None:
        self.username = username
        self.password = password
        self.user_id = 1234567890
        self.speakers: list[FakeSpeaker] = []
        for device in [{}] if devices is None else devices:
            self.add_speaker(**device)
        #: Seconds of speech per character of a text; 0 keeps tests instant.
        self.seconds_per_char = 0.0
        #: Seconds the speaker's own assistant talks after ``hear()``. Set it
        #: high when a test must find the native answer still playing.
        self.native_seconds = 1.0
        #: Seconds a URL plays for.
        self.media_seconds = 0.0
        self.events: list[tuple[str, Any]] = []
        #: Every MIoT action received, as sent: ``{"did", "siid", "aiid", "in"}``.
        self.actions: list[dict[str, Any]] = []
        self.password_logins = self.passtoken_logins = 0
        #: Every time the account site was asked for a login, refused or not.
        self.login_requests = 0
        #: The ``deviceId`` each login came from. Xiaomi wants a verification
        #: code from an id it has not seen, so a client should stick to one.
        self.login_device_ids: list[str] = []
        self.port = 0
        self._sign = _token()
        #: (userId, passToken) pairs that still log in without the password.
        self._logins: set[tuple[str, str]] = set()
        #: STS ticket -> (sid, nonce, ssecurity) of a login not yet collected.
        self._tickets: dict[str, tuple[str, int, str]] = {}
        #: (userId, serviceToken) -> (sid, ssecurity)
        self._grants: dict[tuple[str, str], tuple[str, str]] = {}
        #: Networks from which a saved login is not renewed, as Xiaomi does for
        #: some data centres. A session says where it is with an ``X-Network``
        #: header: ``cloud.session(headers={"X-Network": "datacentre"})``.
        self.distrusted_networks: set[str] = set()
        #: When set, a password login from a device that has not been verified
        #: is asked for this code first, as Xiaomi does for a new device.
        self.verification_code = ""
        #: Client names api.io.mi.com no longer serves, by how they begin.
        self.withdrawn_clients: tuple[str, ...] = ("iOS-14.4-6.0.103",)
        #: How that code reaches the owner: "phone" or "email".
        self.code_by = "phone"
        #: What the request to send it is answered with, when not with success.
        self.code_refusal: dict[str, Any] | None = None
        #: The verification sessions a code was sent in.
        self._code_sessions: set[str] = set()
        #: With a code: land on the "confirm your phone" page after it, which
        #: has to be confirmed before the login goes on.
        self.confirm_phone_page = False
        #: How many text messages with a code were "sent".
        self.codes_sent = 0
        self._verified_devices: set[str] = set()
        self._runner: web.AppRunner | None = None
        self._sessions: list[aiohttp.ClientSession] = []
        self._routes = {
            ("GET", ACCOUNT, "/pass/serviceLogin"): self._service_login,
            ("POST", ACCOUNT, "/pass/serviceLoginAuth2"): self._password_login,
            ("GET", ACCOUNT, "/fe/service/identity/authStart"): self._code_page,
            ("GET", ACCOUNT, "/identity/list"): self._code_methods,
            ("GET", ACCOUNT, "/identity/auth/verifyPhone"): self._code_page,
            ("POST", ACCOUNT, "/identity/auth/sendPhoneTicket"): self._send_code,
            ("POST", ACCOUNT, "/identity/auth/verifyPhone"): self._check_code,
            ("GET", ACCOUNT, "/identity/auth/verifyEmail"): self._code_page,
            ("POST", ACCOUNT, "/identity/auth/sendEmailTicket"): self._send_code,
            ("POST", ACCOUNT, "/identity/auth/verifyEmail"): self._check_code,
            ("GET", ACCOUNT, "/pass/verified"): self._verified,
            ("GET", ACCOUNT, "/fe/service/verifyPhone"): self._code_page,
            ("GET", ACCOUNT, "/pass/confirmed"): self._confirmed,
            ("GET", MINA, "/sts"): self._sts,
            ("GET", MIIO_STS, "/sts"): self._sts,
            ("GET", MINA, "/admin/v2/device_list"): self._mina_devices,
            ("POST", MINA, "/remote/ubus"): self._ubus,
            ("POST", MIIO, "/app/miotspec/action"): self._miio,
            ("POST", MIIO, "/app/home/device_list"): self._miio,
            ("GET", PROFILE, "/device_profile/v2/conversation"): self._conversation,
        }

    # --- running it -----------------------------------------------------
    async def start(self) -> None:
        app = web.Application()
        app.router.add_route("*", "/{path:.*}", self._handle)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.port = site.port

    async def stop(self) -> None:
        """Shut down, closing the sessions that ``session()`` handed out."""
        for session in self._sessions:
            await session.close()
        self._sessions.clear()
        if self._runner:
            await self._runner.cleanup()
        self._runner, self.port = None, 0

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.stop()

    def session(self, **kwargs: Any) -> FakeCloudSession:
        """An HTTP session whose requests to the Xiaomi hosts arrive here."""
        if not self.port:
            raise RuntimeError("start() the fake cloud before asking for a session")
        connector = aiohttp.TCPConnector(resolver=_LocalResolver(self.port))
        session = FakeCloudSession(connector=connector, **kwargs)
        self._sessions.append(session)
        return session

    # --- what a test controls and sees ----------------------------------
    def add_speaker(self, **info: Any) -> FakeSpeaker:
        """Put a speaker on the account; ``info`` overrides device-list fields."""
        number = len(self.speakers) + 1
        suffix = f"-{number}" if number > 1 else ""
        device = {
            "deviceID": f"fake-device-id{suffix}",
            "miotDID": str(123456788 + number),
            "hardware": "LX06",
            "name": f"小爱音箱Pro{suffix}",
            "presence": "online",
        }
        speaker = FakeSpeaker(self, device | info)
        self.speakers.append(speaker)
        return speaker

    def hear(
        self,
        query: str,
        answer: str = NATIVE_ANSWER,
        ts_ms: int | None = None,
        plays: bool = False,
    ) -> dict[str, Any]:
        """Someone said ``query`` to the first speaker; see ``FakeSpeaker.hear``."""
        return self.speakers[0].hear(query, answer, ts_ms, plays)

    def speak_seconds(self, text: str) -> float:
        """How long a speaker takes to say ``text``."""
        return len(text) * self.seconds_per_char

    @property
    def spoken(self) -> list[str]:
        """Texts the first speaker was told to say."""
        return self.speakers[0].spoken

    @property
    def is_playing(self) -> bool:
        """Whether the first speaker is talking or playing right now."""
        return self.speakers[0].is_playing

    def expire_service_tokens(self) -> None:
        """Stop accepting every serviceToken handed out so far; passTokens stay."""
        self._grants.clear()

    def expire_pass_tokens(self) -> None:
        """Make the next login need the password again; serviceTokens stay."""
        self._logins.clear()

    # --- the server -----------------------------------------------------
    async def _handle(self, request: web.Request) -> web.StreamResponse:
        host = request.url.host
        handler = self._routes.get((request.method, site_of(host), request.path))
        if handler is None:
            what = f"{request.method} {host}{request.path}"
            return web.Response(status=404, text=f"the fake Xiaomi cloud has no {what}")
        return await handler(request)

    def _find(self, key: str, value: Any) -> FakeSpeaker | None:
        return next((s for s in self.speakers if str(s.info[key]) == str(value)), None)

    def _refusal(self, request: web.Request) -> web.HTTPUnauthorized:
        self.events.append(("unauthorized", request.path))
        # Not JSON, as from the real services: the client logs in again on this.
        return web.HTTPUnauthorized(text="Unauthorized")

    def _authorize(self, request: web.Request, sid: str) -> str:
        """The ssecurity behind the caller's cookies, which must be good for ``sid``."""
        cookies = request.cookies
        grant = self._grants.get((cookies.get("userId"), cookies.get("serviceToken")))
        if grant is None or grant[0] != sid:
            raise self._refusal(request)
        return grant[1]

    # --- account.xiaomi.com ---------------------------------------------
    async def _service_login(self, request: web.Request) -> web.Response:
        sid, cookies = request.query.get("sid", ""), request.cookies
        self.login_requests += 1
        login = (cookies.get("userId"), cookies.get("passToken"))
        trusted = request.headers.get("X-Network") not in self.distrusted_networks
        if sid in STS_HOSTS and login in self._logins and trusted:
            self.passtoken_logins += 1
            self.events.append(("login-passtoken", sid))
            self.login_device_ids.append(cookies.get("deviceId", ""))
            return self._logged_in(sid, cookies["passToken"])
        # Not logged in: hand out what the password login has to send back.
        callback = f"https://{STS_HOSTS.get(sid, ACCOUNT)}/sts"
        body = {"sid": sid, "_sign": self._sign, "callback": callback}
        body["qs"] = f"%3Fsid%3D{sid}%26_json%3Dtrue"
        return _account_json(LOGIN_FAILED | body)

    async def _password_login(self, request: web.Request) -> web.Response:
        form = await request.post()
        sid = str(form.get("sid"))
        password_hash = hashlib.md5(self.password.encode()).hexdigest().upper()
        given = (form.get("_sign"), form.get("user"), form.get("hash"))
        if sid not in STS_HOSTS or given != (self._sign, self.username, password_hash):
            self.events.append(("login-failed", sid))
            return _account_json(LOGIN_FAILED)
        device = request.cookies.get("deviceId", "")
        if self.verification_code and device not in self._verified_devices:
            # The password is right, but this device is new to the account.
            self.events.append(("code-wanted", sid))
            start = f"/fe/service/identity/authStart?sid={sid}&context=fake-context"
            return _account_json({"code": 0, "notificationUrl": start})
        pass_token = "V1:" + _token()
        self._logins.add((str(self.user_id), pass_token))
        self.password_logins += 1
        self.events.append(("login-password", sid))
        self.login_device_ids.append(device)
        response = self._logged_in(sid, pass_token)
        # The account site also keeps the login in cookies. A client that kept
        # its HTTP session but dropped its token gets back in through these.
        response.set_cookie("userId", str(self.user_id))
        response.set_cookie("passToken", pass_token)
        return response

    # The verification code a new device is asked for, in the steps the client
    # library takes: open the page, ask which way, have the code sent, send it
    # back, follow where that leads, and ask to be logged in once more.
    async def _code_page(self, request: web.Request) -> web.Response:
        return _account_json({"code": 0})

    async def _code_methods(self, request: web.Request) -> web.Response:
        flag = 8 if self.code_by == "email" else 4  # 4: by text message
        response = _account_json({"code": 0, "flag": flag, "options": [flag]})
        response.set_cookie("identity_session", _token())
        return response

    async def _send_code(self, request: web.Request) -> web.Response:
        # Opening the page (GET verifyPhone / verifyEmail) sends nothing: only
        # this request does, for the way the session was told to use.
        way = "email" if request.path.endswith("sendEmailTicket") else "phone"
        form = await request.post()
        if way != self.code_by or (way == "email" and form.get("_flag") != "8"):
            return _account_json({"code": 10031, "desc": "参数错误"})
        if self.code_refusal:
            return _account_json(self.code_refusal)
        self.codes_sent += 1
        self._code_sessions.add(request.cookies.get("identity_session", ""))
        self.events.append(("code-sent", way))
        return _account_json({"code": 0})

    async def _check_code(self, request: web.Request) -> web.Response:
        form = await request.post()
        sent = request.cookies.get("identity_session") in self._code_sessions
        if (
            not sent
            or not self.verification_code
            or form.get("ticket") != self.verification_code
        ):
            self.events.append(("code-wrong", str(form.get("ticket"))))
            return _account_json({"code": 70014, "desc": "验证码错误"})
        device = request.cookies.get("deviceId", "")
        self.events.append(("code-accepted", device))
        return _account_json({"code": 0, "location": f"/pass/verified?device={device}"})

    async def _verified(self, request: web.Request) -> web.Response:
        device = request.query.get("device", "")
        if self.confirm_phone_page:
            confirm = f"/pass/confirmed?device={device}"
            page = URL("/fe/service/verifyPhone").with_query(confirmUrl=confirm)
            raise web.HTTPFound(str(page))
        return self._trust(device)

    async def _confirmed(self, request: web.Request) -> web.Response:
        self.events.append(("phone-confirmed", request.query.get("device", "")))
        return self._trust(request.query.get("device", ""))

    def _trust(self, device: str) -> web.Response:
        """The device is known from now on, and the session is logged in."""
        self._verified_devices.add(device)
        pass_token = "V1:" + _token()
        self._logins.add((str(self.user_id), pass_token))
        self.password_logins += 1
        self.login_device_ids.append(device)
        response = web.Response(text="ok")
        response.set_cookie("userId", str(self.user_id))
        response.set_cookie("passToken", pass_token)
        return response

    def _logged_in(self, sid: str, pass_token: str) -> web.Response:
        """Tell a client that is logged in where to collect its serviceToken."""
        ticket, nonce = secrets.token_hex(16), secrets.randbits(62)
        ssecurity = b64encode(secrets.token_bytes(16)).decode()
        self._tickets[ticket] = (sid, nonce, ssecurity)
        location = f"https://{STS_HOSTS[sid]}/sts?ticket=0&pwd=1&auth={ticket}"
        body = {"code": 0, "desc": "成功", "userId": self.user_id, "nonce": nonce}
        body |= {"passToken": pass_token, "ssecurity": ssecurity, "location": location}
        return _account_json(body)

    async def _sts(self, request: web.Request) -> web.Response:
        query = request.query
        sid, nonce, ssecurity = self._tickets.pop(query.get("auth", ""), ("", 0, ""))
        proof = hashlib.sha1(f"nonce={nonce}&{ssecurity}".encode()).digest()
        wrong_host = STS_HOSTS.get(sid) != site_of(request.url.host)
        if wrong_host or query.get("clientSign") != b64encode(proof).decode():
            return web.Response(status=401, text="invalid ticket or clientSign")
        token = _token()
        self._grants[(str(self.user_id), token)] = (sid, ssecurity)
        response = web.Response(text="ok")
        response.set_cookie("serviceToken", token)
        return response

    # --- api2.mina.mi.com -----------------------------------------------
    async def _mina_devices(self, request: web.Request) -> web.Response:
        self._authorize(request, "micoapi")
        self.events.append(("device-list", "mina"))
        devices = [speaker.info for speaker in self.speakers]
        return web.json_response({"code": 0, "message": "Success", "data": devices})

    async def _ubus(self, request: web.Request) -> web.Response:
        self._authorize(request, "micoapi")
        form = await request.post()
        speaker = self._find("deviceID", form.get("deviceId"))
        call = f"{form.get('path')}.{form.get('method')}"
        message = json.loads(str(form.get("message") or "{}"))
        info = speaker and self._ubus_call(speaker, call, message)
        if info is None:
            error = f"{form.get('deviceId')} cannot do {call} {message}"
            return web.json_response({"code": 1, "message": error})
        data = {"code": 0, "info": json.dumps(info)}
        return web.json_response({"code": 0, "message": UBUS_OK, "data": data})

    def _ubus_call(
        self, speaker: FakeSpeaker, call: str, message: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Carry out one ubus call; ``None`` when the speaker has no such call."""
        ops = {"pause": speaker.pause, "stop": speaker.stop, "play": speaker.resume}
        action = message.get("action")
        if call == "mibrain.text_to_speech":
            speaker.say(str(message["text"]))
        elif call == "mediaplayer.player_get_play_status":
            self.events.append(("status", speaker.device_id))
            return {"status": speaker.status, "volume": speaker.volume, "loop_type": 1}
        elif call == "mediaplayer.player_play_operation" and action in ops:
            self.events.append((action, speaker.device_id))
            ops[action]()
        elif call == "mediaplayer.player_set_volume":
            speaker.volume = int(message["volume"])
            self.events.append(("volume", speaker.volume))
        elif call in ("mediaplayer.player_play_url", "mediaplayer.player_play_music"):
            # Models that need player_play_music get the URL inside a playlist.
            music = json.loads(message.get("music") or "{}").get("payload", {})
            url = message.get("url") or music["audio_items"][0]["stream"]["url"]
            speaker.played.append(url)
            self.events.append(("play-url", url))
            speaker.play(self.media_seconds)
        else:
            return None
        return {}

    # --- api.io.mi.com --------------------------------------------------
    async def _miio(self, request: web.Request) -> web.Response:
        ssecurity = self._authorize(request, "xiaomiio")
        if request.headers.get("User-Agent", "").startswith(self.withdrawn_clients):
            # What a real account got, word for word, for the client name built
            # into miservice 3.0.1. Waiting the 30 seconds changes nothing.
            return web.Response(
                status=429,
                text='{"code":-127, "message":"client withdraw","result":'
                '{"wait_second":30,"toast_message":"","current_nice":0,'
                '"current_thresh":0}}',
            )
        form = await request.post()
        uri = request.path.removeprefix("/app")
        data, nonce, sent = (str(form.get(k)) for k in ("data", "_nonce", "signature"))
        try:
            signed = sent == miio_signature(uri, ssecurity, nonce, data)
        except ValueError:  # the nonce is not even base64
            signed = False
        if not signed:
            return web.json_response({"code": 2, "message": "invalid signature"})
        if uri == "/home/device_list":
            self.events.append(("device-list", "miio"))
            result: dict[str, Any] = {"list": [s.miio for s in self.speakers]}
        else:
            result = self._action(json.loads(data)["params"])
        return web.json_response({"code": 0, "message": "ok", "result": result})

    def _action(self, params: dict[str, Any]) -> dict[str, Any]:
        iid, args = (params["siid"], params["aiid"]), params.get("in") or []
        self.actions.append(params)
        self.events.append(("action", f"{iid[0]}-{iid[1]}"))
        speaker = self._find("miotDID", params["did"])
        if speaker and args and iid == speaker.say_action:
            speaker.say(str(args[0]))
        elif speaker and args and iid == speaker.run_action:
            # The speaker takes the text as said to it, so the text shows up in
            # the conversation history like anything a person says.
            speaker.hear(str(args[0]), answer="")
        result = {"did": params["did"], "miid": 0, "siid": iid[0], "aiid": iid[1]}
        return result | {"code": 0 if speaker else DEVICE_OFFLINE, "exe_time": 0}

    # --- userprofile.mina.mi.com ----------------------------------------
    async def _conversation(self, request: web.Request) -> web.Response:
        self._authorize(request, "micoapi")
        speaker = self._find("deviceID", request.cookies.get("deviceId"))
        if speaker is None:
            raise self._refusal(request)
        self.events.append(("conversation-poll", speaker.device_id))
        before = int(request.query.get("timestamp") or time.time() * 1000)
        limit = int(request.query.get("limit") or 2)
        records: list[dict[str, Any]] = []
        if request.query.get("hardware") == speaker.hardware:
            older = [r for r in reversed(speaker.records) if r["time"] <= before]
            records = older[:limit]
        end = records[-1]["time"] - 1 if records else before
        inner = {"bitSet": [0, 1, 1], "records": records, "nextEndTime": end}
        data = json.dumps(inner, ensure_ascii=False, separators=(",", ":"))
        return web.json_response({"code": 0, "message": "Success", "data": data})


class _LocalResolver(AbstractResolver):
    """Resolves the Xiaomi host names to the fake server, and nothing else."""

    def __init__(self, port: int) -> None:
        self._port = port

    async def resolve(
        self, host: str, port: int = 0, family: socket.AddressFamily = socket.AF_INET
    ) -> list[ResolveResult]:
        if site_of(host) is None:
            raise OSError(f"the fake Xiaomi cloud does not stand in for {host}")
        numeric = {"family": socket.AF_INET, "proto": 0, "flags": socket.AI_NUMERICHOST}
        return [{"hostname": host, "host": "127.0.0.1", "port": self._port, **numeric}]

    async def close(self) -> None:
        pass


with warnings.catch_warnings():
    # aiohttp discourages subclassing, but ``_request`` is the one place every
    # request passes through, whichever helper made it.
    warnings.simplefilter("ignore", DeprecationWarning)

    class FakeCloudSession(aiohttp.ClientSession):
        """Sends requests for the Xiaomi hosts to the fake, and no others anywhere.

        The URL keeps its host name, so cookies and the ``Host`` header behave as
        they do against the real services. Only the scheme changes, because the
        fake speaks plain HTTP; the session's resolver supplies the address.
        """

        async def _request(
            self, method: str, str_or_url: Any, **kwargs: Any
        ) -> aiohttp.ClientResponse:
            url = URL(str_or_url)
            if site_of(url.host) is None:
                raise UnknownHost(
                    f"{method} {url}: {url.host!r} is not a Xiaomi host the fake "
                    "cloud stands in for, and tests must not reach the internet"
                )
            return await super()._request(method, url.with_scheme("http"), **kwargs)
