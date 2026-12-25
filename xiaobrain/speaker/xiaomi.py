"""A Xiaomi AI speaker, reached entirely through the owner's Xiaomi cloud account.

Nothing runs on the speaker and nothing has to be on its network: hearing is a
poll of the account's conversation history, speaking is a cloud call that makes
the speaker read text aloud. That is what lets this run on any internet host.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import miservice
from aiohttp import ClientSession, ClientTimeout
from miservice import MiIOService, MiNAService, MiTokenStore
from miservice.miaccount import ACCOUNT_BASE, UA_OTP
from yarl import URL

from xiaobrain.config import Settings
from xiaobrain.speaker.base import Speaker, Utterance
from xiaobrain.text import for_speech, speech_seconds

log = logging.getLogger("xiaobrain.speaker")

CONVERSATION_URL = (
    "https://userprofile.mina.mi.com/device_profile/v2/conversation"
    "?source=dialogu&hardware={hardware}&timestamp={timestamp}&limit=2"
)
#: What a re-login needs to stay the same device in Xiaomi's eyes.
PASS_TOKEN_KEYS = ("deviceId", "userId", "passToken")
TOKEN_ENV = "XIAOBRAIN_MI_TOKEN"

# MIoT actions per speaker model: (say this text, run this text as if spoken).
MIOT_ACTIONS = {
    "LX06": ("5-1", "5-5"),
    "L05B": ("5-3", "5-4"),
    "S12": ("5-1", "5-5"),
    "S12A": ("5-1", "5-5"),
    "LX01": ("5-1", "5-5"),
    "L06A": ("5-1", "5-5"),
    "LX04": ("5-1", "5-4"),
    "L05C": ("5-3", "5-4"),
    "L17A": ("7-3", "7-4"),
    "X08E": ("7-3", "7-4"),
    "LX05A": ("5-1", "5-5"),
    "LX5A": ("5-1", "5-5"),
    "L07A": ("5-1", "5-5"),
    "L15A": ("7-3", "7-4"),
    "X6A": ("7-3", "7-4"),
    "X10A": ("7-3", "7-4"),
}
DEFAULT_MIOT_ACTIONS = ("5-1", "5-5")
#: Models that ignore the cloud text-to-speech call and need the MIoT action.
COMMAND_TTS_MODELS = frozenset({"LX04", "X10A", "L05B", "L05C"})


class SpeakerError(Exception):
    """The speaker cannot be reached or the Xiaomi login does not work."""


class LoginRejected(SpeakerError):
    """Xiaomi no longer accepts the service token."""


class KeepingTokenStore(MiTokenStore):
    """A token file that keeps the account identity through failed requests.

    The upstream client erases the whole token when a request is rejected and
    whenever a login attempt fails, even for a network hiccup. It then logs in as
    a brand-new device, which makes Xiaomi ask for a verification code that an
    unattended host cannot enter. Here "erase" only drops the service tokens:
    the device id and passToken stay, so the next attempt renews silently.
    """

    async def save_token(self, token: dict | None = None) -> None:
        if token:
            await super().save_token(token)
            return
        saved = await self.load_token()
        if saved and all(key in saved for key in PASS_TOKEN_KEYS):
            await super().save_token({key: saved[key] for key in PASS_TOKEN_KEYS})


class MiAccount(miservice.MiAccount):
    """The upstream account, starting every attempt from the saved identity."""

    async def _remember(self) -> None:
        if self.token is None and self.token_store:
            self.token = await self.token_store.load_token()

    async def mi_request(self, sid, url, data, headers, relogin=True):
        await self._remember()
        return await super().mi_request(sid, url, data, headers, relogin)

    async def login(self, sid):
        await self._remember()
        return await super().login(sid)

    async def _serviceLogin(self, uri, data=None):
        if uri == "serviceLoginAuth2" and not (self.username and self.password):
            # The saved login is no longer accepted and there is no password to
            # fall back on. Posting an empty one would only count as a failed
            # login against the account.
            raise Exception("the saved Xiaomi login has expired")
        return await super()._serviceLogin(uri, data)

    def request(self, url, method="GET", **kwargs):
        request = super().request(url, method, **kwargs)
        headers = kwargs.get("headers") or {}
        if method == "GET" and headers.get("User-Agent") == UA_OTP:
            return self._confirm_phone(request, kwargs)
        return request

    @asynccontextmanager
    async def _confirm_phone(self, request, kwargs):
        # After a verification code, Xiaomi may land on a "confirm your phone"
        # page whose confirmUrl has to be visited before the login resumes.
        async with request as response:
            yield response
            page = response.url
            confirm = page.query.get("confirmUrl")
            if (
                str(page.origin()) != ACCOUNT_BASE
                or page.path != "/fe/service/verifyPhone"
                or not confirm
            ):
                return
        target = page.join(URL(confirm))
        if str(target.origin()) != ACCOUNT_BASE:
            raise ValueError("Unexpected Xiaomi phone confirmation URL")
        async with super().request(str(target), **kwargs) as confirmation:
            confirmation.raise_for_status()
            await confirmation.read()


def bootstrap_token(token_path: str | Path, encoded: str | None) -> bool:
    """Create the token file from ``XIAOBRAIN_MI_TOKEN`` when it does not exist.

    A cloud host has no terminal for a verification code, so the login is done
    once on a personal computer and carried over as one secret.
    """
    path = Path(token_path)
    if path.exists() or not encoded:
        return False
    try:
        token = json.loads(base64.b64decode(encoded, validate=True))
    except (binascii.Error, ValueError) as error:
        raise SpeakerError(
            f"{TOKEN_ENV} is not valid; create it again with `xiaobrain login --export`"
        ) from error
    if not isinstance(token, dict) or not all(k in token for k in PASS_TOKEN_KEYS):
        raise SpeakerError(f"{TOKEN_ENV} does not contain a Xiaomi login token")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(token, indent=2))
    path.chmod(0o600)
    return True


def export_token(token_path: str | Path) -> str:
    """The token file as one line, for a secret store."""
    return base64.b64encode(Path(token_path).read_bytes()).decode()


class XiaomiSpeaker(Speaker):
    def __init__(
        self,
        settings: Settings,
        session: ClientSession | None = None,
        otp_callback: Any = None,
    ) -> None:
        self.settings = settings
        self._own_session = session is None
        self.session = session or ClientSession()
        self._otp_callback = otp_callback
        self.account: MiAccount | None = None
        self.mina: MiNAService | None = None
        self.miio: MiIOService | None = None
        self.device: dict[str, Any] = {}
        self.device_id = ""
        self.hardware = settings.hardware
        self.did = settings.mi_did
        self._pending: deque[Utterance] = deque()
        #: Time of the newest conversation record seen; ``None`` until the first poll.
        self._last_ts: int | None = None
        self._failures = 0
        self._login_failures = 0
        #: Base of the exponential wait between failed polls, in seconds.
        self.backoff = 2.0
        #: Scales the waits while the speaker talks; tests set it near zero.
        self.pace = 1.0
        self.last_error = ""
        self.last_poll_ms = 0
        self.heard = 0

    # --- connecting -----------------------------------------------------
    async def connect(self) -> None:
        """Set up the account. The login itself happens on the first request."""
        if self.account:
            return
        settings = self.settings
        bootstrap_token(settings.token_path, os.environ.get(TOKEN_ENV))
        if not self._can_log_in():
            # Nothing to log in with: say so instead of sending Xiaomi an empty
            # login, which only adds a failed attempt to the account.
            raise SpeakerError(self._login_help(Exception("no login")))
        Path(settings.token_path).parent.mkdir(parents=True, exist_ok=True)
        options = {"otp_callback": self._otp_callback} if self._otp_callback else {}
        self.account = MiAccount(
            self.session,
            settings.account,
            settings.password,
            KeepingTokenStore(settings.token_path),
            **options,
        )
        self.mina = MiNAService(self.account)
        self.miio = MiIOService(self.account)

    async def start(self) -> None:
        await self.connect()
        self.device = self._pick(await self.devices())
        self.device_id = self.device["deviceID"]
        self.hardware = self.device.get("hardware") or self.settings.hardware
        self.did = str(self.settings.mi_did or self.device.get("miotDID") or "")
        if not self.hardware:
            raise SpeakerError("Cannot tell the speaker model; set `hardware`.")
        log.info("Using speaker %r (model %s)", self.device.get("name"), self.hardware)

    async def devices(self) -> list[dict[str, Any]]:
        """All speakers on the account. Logs in when needed."""
        try:
            devices = await self.mina.device_list()
        except Exception as error:
            raise SpeakerError(self._login_help(error)) from error
        return devices or []

    def _can_log_in(self) -> bool:
        settings = self.settings
        return Path(settings.token_path).exists() or bool(
            settings.account and settings.password
        )

    def _login_help(self, error: Exception) -> str:
        """Why the login failed and what to do, for a terminal or a status page."""
        reason = getattr(self.account, "_login_error", None) or str(error)
        if not self._can_log_in():
            return (
                "No Xiaomi login yet. Run `xiaobrain login` on a computer with a "
                f"terminal. For an unattended host, set {TOKEN_ENV} to the output "
                "of `xiaobrain login --export`."
            )
        hint = ""
        if "70016" in reason:
            hint = (
                " Code 70016 means Xiaomi rejected the account or password, or "
                "wants to verify this network first; check the password and try "
                "from your home network."
            )
        return (
            f"Xiaomi login failed: {reason}.{hint} Once `xiaobrain login` works on "
            "a computer with a terminal, an unattended host gets the login from "
            f"{TOKEN_ENV} (the output of `xiaobrain login --export`) or from the "
            f"token file copied to {self.settings.token_path}."
        )

    def _pick(self, devices: list[dict[str, Any]]) -> dict[str, Any]:
        settings = self.settings
        if not devices:
            raise SpeakerError("This Xiaomi account has no speaker.")
        matches = devices
        if settings.mi_did:
            matches = [d for d in devices if str(d.get("miotDID")) == settings.mi_did]
        elif settings.device_name:
            matches = [d for d in devices if settings.device_name in d.get("name", "")]
        elif settings.hardware:
            matches = [d for d in devices if d.get("hardware") == settings.hardware]
        if len(matches) == 1:
            return matches[0]
        listing = ", ".join(
            f"{d.get('name')} (hardware {d.get('hardware')}, mi_did {d.get('miotDID')})"
            for d in devices
        )
        problem = (
            "No speaker matches the settings"
            if not matches
            else ("More than one speaker matches")
        )
        raise SpeakerError(
            f"{problem}. Set `mi_did` or `device_name` to choose one of: {listing}"
        )

    # --- hearing --------------------------------------------------------
    async def listen(self) -> Utterance:
        while True:
            if self._pending:
                return self._pending.popleft()
            started = time.monotonic()
            try:
                records = await self._fetch_records()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                await self._recover(error)
                continue
            self._failures = 0
            self.last_error = ""
            self.last_poll_ms = int(time.time() * 1000)
            self._accept(records)
            if not self._pending:
                elapsed = time.monotonic() - started
                await asyncio.sleep(max(0.0, self.settings.poll_interval - elapsed))

    def _accept(self, records: list[dict[str, Any]]) -> None:
        newest = max((r.get("time") or 0 for r in records), default=0)
        if self._last_ts is None:
            # First look: whatever is already there was said before we started.
            self._last_ts = newest
            return
        fresh = [r for r in records if (r.get("time") or 0) > self._last_ts]
        for record in sorted(fresh, key=lambda r: r["time"]):
            self._last_ts = record["time"]
            query = (record.get("query") or "").strip()
            if not query:
                continue
            self.heard += 1
            self._pending.append(
                Utterance(query, record["time"], _native_answer(record), record)
            )

    async def _cookies(self) -> dict[str, str]:
        token = self.account.token
        if not token or "micoapi" not in token:
            if not await self.account.login("micoapi"):
                raise SpeakerError(self._login_help(Exception("no valid token")))
            token = self.account.token
        return {
            "deviceId": self.device_id,
            "serviceToken": token["micoapi"][1],
            "userId": str(token["userId"]),
        }

    async def _fetch_records(self) -> list[dict[str, Any]]:
        url = CONVERSATION_URL.format(
            hardware=self.hardware, timestamp=int(time.time() * 1000)
        )
        async with self.session.get(
            url, cookies=await self._cookies(), timeout=ClientTimeout(total=15)
        ) as response:
            if response.status in (401, 403):
                raise LoginRejected(f"conversation API answered HTTP {response.status}")
            if response.status != 200:
                raise SpeakerError(f"conversation API answered HTTP {response.status}")
            try:
                payload = await response.json(content_type=None)
            except ValueError as error:
                # What an expired service token usually looks like.
                raise LoginRejected(
                    "conversation API did not answer with JSON"
                ) from error
        if not isinstance(payload, dict) or payload.get("code") != 0:
            raise SpeakerError(f"conversation API refused the request: {payload}")
        data = payload.get("data")
        if not data:
            return []
        return json.loads(data).get("records") or []

    async def _recover(self, error: Exception) -> None:
        """Renew the login when it was rejected, and back off when failures repeat."""
        self._failures += 1
        self.last_error = str(error)
        log.warning("Listening failed (%d in a row): %s", self._failures, error)
        rejected = isinstance(error, LoginRejected)
        if rejected or self._failures >= 2:
            # The conversation API can reject a service token the speaker API
            # still accepts, so renew it here rather than wait for a speaker call.
            renewed = False
            try:
                renewed = await self.account.login("micoapi")
            except Exception as login_error:  # never let the listener die
                log.warning("Renewing the Xiaomi login failed: %s", login_error)
            if renewed:
                self._login_failures = 0
            else:
                self._login_failures += 1
                self.last_error = self._login_help(error)
                log.error(self.last_error)
                # A login that keeps failing needs a person. Keep trying, but
                # rarely, so the account is not flooded with failed logins.
                wait = self.backoff**4 * 2 ** min(self._login_failures, 6)
                await asyncio.sleep(min(self.backoff**4 * 60, wait))
                return
        if rejected and self._failures == 1:
            return  # try again right away with the renewed token
        await asyncio.sleep(min(60.0, self.backoff ** min(self._failures, 6)))

    # --- speaking -------------------------------------------------------
    @property
    def _actions(self) -> tuple[str, str]:
        return MIOT_ACTIONS.get(self.hardware, DEFAULT_MIOT_ACTIONS)

    @property
    def _tts_by_command(self) -> bool:
        if self.settings.tts_via == "auto":
            return self.hardware in COMMAND_TTS_MODELS
        return self.settings.tts_via == "command"

    async def _action(self, action: str, args: list[Any]) -> None:
        if not self.did:
            raise SpeakerError(
                "`mi_did` is needed for this speaker; set it in the settings."
            )
        siid, aiid = (int(part) for part in action.split("-"))
        await self.miio.miot_action(self.did, (siid, aiid), args)

    async def say(self, text: str) -> None:
        text = for_speech(text)
        if not text:
            return
        if self._tts_by_command:
            await self._action(self._actions[0], [text])
        elif not await self.mina.text_to_speech(self.device_id, text):
            raise SpeakerError("The speaker refused the text-to-speech request.")
        # There is no "finished speaking" signal: wait the estimated time, then
        # until the speaker reports it is idle.
        await asyncio.sleep(speech_seconds(text) * self.pace)
        for _ in range(20):
            if not await self.is_playing():
                break
            await asyncio.sleep(self.pace)

    async def is_playing(self) -> bool:
        try:
            status = await self.mina.player_get_status(self.device_id)
        except Exception as error:
            log.debug("Could not read the playback status: %s", error)
            return False
        return (status or {}).get("status") == 1

    async def interrupt(self) -> None:
        if await self.is_playing():
            try:
                await self.mina.player_pause(self.device_id)
            except Exception as error:
                log.debug("Could not pause the speaker: %s", error)

    async def wake(self) -> None:
        # Running the wake word as a spoken command opens the microphone.
        await self._action(self._actions[1], [self.settings.wake_word, 0])

    async def close(self) -> None:
        if self._own_session:
            await self.session.close()

    def describe(self) -> dict[str, Any]:
        return {
            "speaker": self.device.get("name", ""),
            "hardware": self.hardware,
            "mi_did": self.did,
            "heard": self.heard,
            "last_poll_ms": self.last_poll_ms,
            "last_error": self.last_error,
        }


def _native_answer(record: dict[str, Any]) -> str:
    for answer in record.get("answers") or []:
        text = (answer.get("tts") or {}).get("text")
        if text:
            return text
    return ""
