"""A Xiaomi AI speaker, reached entirely through the owner's Xiaomi cloud account.

Nothing runs on the speaker and nothing has to be on its network: hearing is a
poll of the account's conversation history, speaking is a cloud call that makes
the speaker read text aloud. That is what lets this run on any internet host.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import json
import logging
import os
import time
from collections import deque
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

import miservice
from aiohttp import ClientError, ClientSession, ClientTimeout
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
#: During a long run of failed polls, try a renewal every this many failures.
RENEW_EVERY = 20
#: Models that ignore the cloud text-to-speech call and need the MIoT action.
COMMAND_TTS_MODELS = frozenset({"LX04", "X10A", "L05B", "L05C"})


class SpeakerError(Exception):
    """The speaker cannot be reached or the Xiaomi login does not work."""


class LoginRejected(SpeakerError):
    """Xiaomi no longer accepts the service token."""


def _write_private(path: str, text: str) -> None:
    """Replace ``path`` in one step, so a reader never sees a half-written file.

    Where the file cannot be replaced (a single file mounted into a container,
    a directory that cannot be written), it is written in place instead.
    """
    temporary = f"{path}.{os.getpid()}.tmp"
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w") as f:
            f.write(text)
        os.replace(temporary, path)
    except OSError:
        with suppress(OSError):
            os.unlink(temporary)
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w") as f:
            f.write(text)


def _is_login(token: dict) -> bool:
    """Whether a token file's content is a login: it has the account identity."""
    return all(key in token for key in PASS_TOKEN_KEYS)


def _as_saved(token: dict) -> dict:
    """``token`` as it reads back from the file (JSON has lists, not tuples)."""
    return json.loads(json.dumps(token))


class KeepingTokenStore(MiTokenStore):
    """A token file that keeps the account identity through failed requests.

    The upstream client erases the whole token when a request is rejected and
    whenever a login attempt fails, even for a network hiccup. It then logs in as
    a brand-new device, which makes Xiaomi ask for a verification code that an
    unattended host cannot enter. Here "erase" drops only what was rejected: the
    device id and passToken always stay, so the next attempt renews silently.
    """

    #: The service whose token was just rejected. Only that entry is dropped;
    #: without it every service token goes and the identity is all that is kept.
    rejected: str | None = None
    #: What the file held when this process last read or wrote it. When it
    #: holds anything else, someone else put that there: a new login.
    disk: dict | None = None
    #: `status()` of the file when it was last read to see whether it is new.
    looked_at: tuple[int, int, int] | None | bool = False
    #: A token that could not be written. The upstream client reads the file
    #: again after every rejected request, so it has to be served from here.
    _unsaved: dict | None = None
    _warned = False
    _warned_not_a_login = False

    async def load_token(self) -> dict | None:
        if self._unsaved is not None:
            return dict(self._unsaved)
        found = await self.on_disk()
        if found and not _is_login(found):
            # A service token without the identity it belongs to cannot be
            # used; the upstream client would fail on it with a KeyError.
            if not self._warned_not_a_login:
                log.warning(
                    "The token file at %s is not a Xiaomi login; ignoring it.",
                    self.token_path,
                )
            self._warned_not_a_login = True
            return None
        return found

    async def on_disk(self) -> dict | None:
        """What the file itself holds, whoever wrote it."""
        return await super().load_token()

    def status(self) -> tuple[int, int, int] | None:
        """Changes whenever the file is written or replaced; cheap to ask."""
        try:
            found = os.stat(self.token_path)
        except OSError:
            return None
        return found.st_ino, found.st_size, found.st_mtime_ns

    def adopt(self, token: dict | None) -> None:
        """Note what the file holds now, as read or as put there by someone."""
        self.disk = _as_saved(token) if token else None
        self._unsaved = None

    async def save_token(self, token: dict | None = None) -> None:
        """Write a new login, or (without ``token``) forget what was rejected.

        The file is rewritten with an older token only while it still holds
        what this process last read or wrote. A file that is gone, or holds
        something else (a copy under way, a hand-made file), is left as it
        is and the login goes on from memory; a new login that someone has
        put there is taken up at the next request (`MiAccount.take_new_file`).
        """
        if not token:
            found = await self.on_disk()
            ours = found == self.disk
            if not ours and found and _is_login(found):
                return
            saved = self._unsaved or (found if ours else None) or self.disk
            if not saved:
                return
            if self.rejected:
                token = {k: v for k, v in saved.items() if k != self.rejected}
            else:
                token = {key: saved[key] for key in PASS_TOKEN_KEYS}
            if not ours:
                self._unsaved = token
                return
        await self._write(token)

    async def keep(self, token: dict) -> None:
        """Put ``token`` back after a login that failed: nothing was learnt
        about it. As in `save_token`, a file that is not ours is not written."""
        if await self.on_disk() == self.disk:
            await self._write(token)
        else:
            self._unsaved = dict(token)

    async def _write(self, token: dict) -> None:
        text = json.dumps(token, indent=2)
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(None, _write_private, self.token_path, text)
        except OSError as error:
            # The login still works, from here; it is lost at the next restart.
            self._unsaved = dict(token)
            if not self._warned:
                log.warning(
                    "Could not save the Xiaomi login to %s: %s",
                    self.token_path,
                    error,
                )
            self._warned = True
        else:
            self.adopt(token)


class MiAccount(miservice.MiAccount):
    """The upstream account, made safe to leave running without a person.

    It starts every attempt from the saved identity, lets one call at a time
    touch the token, never loses a token because a renewal failed, and stops
    asking Xiaomi once only a person can fix the login.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._lock = asyncio.Lock()
        self._owner: asyncio.Task[Any] | None = None
        #: Why the login now needs a person (wrong password, expired login,
        #: verification code). Empty while trying again can still help.
        self.needs_person = ""
        #: Token files a login was refused with while only a person could
        #: help. The same file again is no reason to ask Xiaomi once more.
        self._refused: list[dict] = []
        #: Files taken from disk since the last login that worked.
        self._taken: list[dict] = []
        #: How many token files were taken up so far.
        self.taken_up = 0
        #: Set when the last login attempt never got an answer from Xiaomi.
        self.unreachable = ""

    @asynccontextmanager
    async def _exclusive(self):
        """One call at a time; the upstream retry re-enters from the same task."""
        task = asyncio.current_task()
        if self._owner is task:
            yield
            return
        async with self._lock:
            self._owner = task
            try:
                yield
            finally:
                self._owner = None

    def unblock(self) -> None:
        """Allow logins again, after new credentials were given."""
        self.needs_person = ""
        self._refused.clear()

    async def take_new_file(self) -> bool:
        """Take up a token file that someone else has put in place.

        This is the one place that decides whether the file is somebody
        else's: a login made on another computer and copied here, or made by
        `xiaobrain login` next to a running service. It is asked before the
        token is used or written anywhere, so a new file is never overwritten
        with an old token and never waits for the old one to fail first.
        """
        store = self.token_store
        status = store.status()
        if status == store.looked_at:
            return False  # the file has not been touched since the last look
        found = await store.on_disk()
        store.looked_at = status
        if not found or found == store.disk:
            return False
        if not _is_login(found):
            return False  # half-copied, or not a login: keep what there is
        starting = store.disk is None and self.token is None
        store.adopt(found)
        if found in self._refused:
            return False  # the very file a login was already refused with
        self.token = dict(found)
        self._taken = [*self._taken[-3:], dict(found)]
        self.taken_up += 1
        self.needs_person = ""
        if not starting:
            log.info("Using the new Xiaomi token file at %s", store.token_path)
        return True

    async def refresh(self) -> bool:
        """`take_new_file` for callers that are not inside a request."""
        async with self._exclusive():
            return await self.take_new_file()

    async def _remember(self) -> None:
        store = self.token_store
        if self.token is None and store:
            self.token = await store.load_token()
            if store._unsaved is None:
                store.adopt(self.token)

    async def mi_request(self, sid, url, data, headers, relogin=True):
        async with self._exclusive():
            await self.take_new_file()
            await self._remember()
            self.token_store.rejected = sid
            try:
                return await super().mi_request(sid, url, data, headers, relogin)
            finally:
                self.token_store.rejected = None

    async def login(self, sid, fresh=False):
        """Log in for ``sid``. ``fresh`` asks Xiaomi even when a token file that
        has just been taken up already holds a token for it."""
        async with self._exclusive():
            taken = await self.take_new_file()
            if self.needs_person:
                # Asking again would only add a failed login, or another
                # verification text message, to the account.
                self._login_error = self.needs_person
                return False
            if taken and not fresh and sid in (self.token or {}):
                # The file may carry the old passToken with fresh service
                # tokens (a login renewed at home): use what it brings.
                return True
            await self._remember()
            before = dict(self.token) if self.token else None
            self.unreachable = ""
            self._login_error = None
            try:
                succeeded = await super().login(sid)
            except BaseException:
                self.token = before  # cancelled half-way: as if never tried
                raise
            if succeeded:
                self._refused.clear()
                self._taken.clear()
                return True
            if await self.take_new_file():
                # A new file arrived while Xiaomi was being asked; it stays.
                return sid in (self.token or {})
            if before:
                # Upstream forgot everything, but a failed login says nothing
                # about the tokens there were. (A token Xiaomi rejected is
                # already gone at this point.)
                self.token = before
                await self.token_store.keep(before)
            if self.needs_person:
                # Only a file that differs from all of these lifts the block.
                seen = (*self._taken, before, await self.token_store.on_disk())
                self._refused = [_as_saved(token) for token in seen if token]
            return False

    async def _serviceLogin(self, uri, data=None):
        if uri == "serviceLoginAuth2" and not (self.username and self.password):
            # The saved login is no longer accepted and there is no password to
            # fall back on. Posting an empty one would only count as a failed
            # login against the account.
            self.needs_person = "the saved Xiaomi login has expired"
            raise Exception(self.needs_person)
        try:
            response = await super()._serviceLogin(uri, data)
        except (ClientError, TimeoutError, OSError) as error:
            self.unreachable = str(error) or type(error).__name__
            raise
        if uri == "serviceLoginAuth2":
            code = response.get("code")
            if code != 0:
                self.needs_person = (
                    f"Xiaomi rejected the account or password (code {code})"
                )
            elif response.get("notificationUrl") and not self.otp_callback:
                self.needs_person = "Xiaomi wants a verification code"
        return response

    async def _securityTokenService(self, location, nonce, ssecurity):
        try:
            return await super()._securityTokenService(location, nonce, ssecurity)
        except (ClientError, TimeoutError, OSError) as error:
            self.unreachable = str(error) or type(error).__name__
            raise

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


def decode_token(encoded: str) -> dict:
    """The login in a ``XIAOBRAIN_MI_TOKEN`` secret, or a ``SpeakerError``.

    A secret that was cut short on its way (a long line pasted at a terminal
    prompt) fails here.
    """
    try:
        token = json.loads(base64.b64decode(encoded.strip(), validate=True))
    except (binascii.Error, ValueError) as error:
        raise SpeakerError(
            f"{TOKEN_ENV} is not valid (it may have been cut short); create it "
            "again with `xiaobrain login --export`"
        ) from error
    if not isinstance(token, dict) or not all(k in token for k in PASS_TOKEN_KEYS):
        raise SpeakerError(f"{TOKEN_ENV} does not contain a Xiaomi login token")
    return token


def bootstrap_token(token_path: str | Path, encoded: str | None) -> bool:
    """Write the token file from the ``XIAOBRAIN_MI_TOKEN`` secret.

    A cloud host has no terminal for a verification code, so the login is done
    once on a personal computer and carried over as one secret. The secret is
    applied when there is no token file yet and again whenever the secret itself
    changes, which is how an expired login is replaced. A secret that is not
    valid leaves a token file that is already there in use.
    """
    path = Path(token_path)
    if not encoded:
        return False
    marker = path.with_name(path.name + ".secret")
    digest = hashlib.sha256(encoded.strip().encode()).hexdigest()
    applied = marker.read_text().strip() if marker.exists() else ""
    if path.exists() and applied == digest:
        return False
    try:
        token = decode_token(encoded)
    except SpeakerError as error:
        if not path.exists():
            raise
        # The login on disk may be perfectly good; a damaged secret is no
        # reason to stop using it.
        log.warning("%s. The saved login at %s stays in use.", error, path)
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_private(str(path), json.dumps(token, indent=2))
    marker.write_text(digest)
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
        # Every request to Xiaomi is bounded: one that hangs would hold the
        # account, and with it speaking and listening, for aiohttp's five minutes.
        self.session = session or ClientSession(timeout=ClientTimeout(total=30))
        self._otp_callback = otp_callback
        #: What is wrong with the login secret in the environment, if anything.
        self._secret_problem = ""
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
        #: When the last poll succeeded (monotonic), and how long a gap makes
        #: what was said in between too old to answer.
        self._last_ok = 0.0
        self.stale_after = 30.0
        #: Scales every wait after a failed poll; tests set it near zero.
        self.backoff = 1.0
        #: Whether a renewal was already tried in the current run of failures.
        self._renew_tried = False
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
        secret = os.environ.get(TOKEN_ENV, "").strip()
        bootstrap_token(settings.token_path, secret)
        self._secret_problem = ""
        if secret:
            try:
                decode_token(secret)
            except SpeakerError as error:
                # The saved login is in use instead. Should that one fail, the
                # owner has to be told that the secret is the trouble.
                self._secret_problem = str(error)
        if not self._can_log_in():
            # Nothing to log in with: say so instead of sending Xiaomi an empty
            # login, which only adds a failed attempt to the account.
            raise SpeakerError(self._login_help(Exception("no login")))
        Path(settings.token_path).parent.mkdir(parents=True, exist_ok=True)
        self.account = MiAccount(
            self.session,
            settings.account,
            settings.password,
            KeepingTokenStore(settings.token_path),
            # Passed even when None: the upstream default would prompt on the
            # terminal, and before prompting it has Xiaomi text a code. Only
            # `xiaobrain login` may do that.
            otp_callback=self._otp_callback,
        )
        self.mina = MiNAService(self.account)
        self.miio = MiIOService(self.account)

    async def login(self) -> bool:
        """Prove the login now, with fresh tokens for both Xiaomi services."""
        self.account.unblock()
        for service in ("micoapi", "xiaomiio"):
            if not await self.account.login(service, fresh=True):
                return False
        return True

    def use_credentials(self, account: str, password: str) -> None:
        """Take a newly entered account and password for the next login."""
        self.settings.account = self.account.username = account
        self.settings.password = self.account.password = password
        self.account.unblock()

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
            if "Login failed" in str(error) or self.account.needs_person:
                raise SpeakerError(self._login_help(error)) from error
            reason = str(error) or type(error).__name__
            raise SpeakerError(
                f"Xiaomi did not answer the request for the speaker list: {reason}"
            ) from error
        return devices or []

    def _can_log_in(self) -> bool:
        settings = self.settings
        return Path(settings.token_path).exists() or bool(
            settings.account and settings.password
        )

    def _login_help(self, error: Exception) -> str:
        """Why the login failed and what to do, for a terminal or a status page."""
        if not self._can_log_in():
            return (
                "No Xiaomi login yet. Run `xiaobrain login` on a computer with a "
                f"terminal. For an unattended host, set {TOKEN_ENV} to the output "
                "of `xiaobrain login --export`."
            )
        account = self.account
        if account is not None and account.needs_person:
            reason = account.needs_person
            hint = ""
            if "70016" in reason:
                hint = (
                    " Code 70016 means the account or password is wrong, or "
                    "Xiaomi wants to verify this network first; try from your "
                    "home network."
                )
            note = f" Note: {self._secret_problem}." if self._secret_problem else ""
            return (
                f"Xiaomi login failed: {reason}.{hint} Run `xiaobrain login` on "
                "a computer with a terminal. An unattended host then gets the "
                f"login from {TOKEN_ENV} (the output of `xiaobrain login "
                f"--export`) or from the token file copied to "
                f"{self.settings.token_path}.{note}"
            )
        if account is not None and account.unreachable:
            # Xiaomi was not reached; the login itself may be perfectly fine.
            return f"Could not reach Xiaomi to log in: {account.unreachable}."
        reason = (
            getattr(account, "_login_error", None) or str(error) or type(error).__name__
        )
        if "OTP verification failed" in str(reason):
            return (
                "Xiaomi did not accept the verification code. Run `xiaobrain "
                "login` again; a new code is sent each time."
            )
        return f"Xiaomi did not complete the login: {reason}."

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
            if self._last_ok and started - self._last_ok > self.stale_after:
                # Back after being deaf for a while: answering what was said
                # in the meantime would come out of nowhere, so start afresh.
                self._last_ts = None
            self._last_ok = started
            self._failures = 0
            self._renew_tried = False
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
                Utterance(
                    query,
                    record["time"],
                    _native_answer(record),
                    _native_action(record),
                    record,
                )
            )

    def _cookies(self) -> dict[str, str]:
        token = self.account.token
        if not token or "micoapi" not in token:
            # The renewal belongs to `_recover`, in one place.
            raise LoginRejected("the Xiaomi login has to be renewed")
        return {
            "deviceId": self.device_id,
            "serviceToken": token["micoapi"][1],
            "userId": str(token["userId"]),
        }

    async def _fetch_records(self) -> list[dict[str, Any]]:
        url = CONVERSATION_URL.format(
            hardware=self.hardware, timestamp=int(time.time() * 1000)
        )
        # A token file copied here is used from the next poll on, whether the
        # old login had failed or not.
        if await self.account.refresh():
            # Should Xiaomi refuse its token too, that is a first refusal and
            # is answered with a renewal at once.
            self._renew_tried = False
        try:
            async with self.session.get(
                url, cookies=self._cookies(), timeout=ClientTimeout(total=15)
            ) as response:
                if response.status in (401, 403):
                    raise LoginRejected(
                        f"conversation API answered HTTP {response.status}"
                    )
                if response.status != 200:
                    raise SpeakerError(
                        f"conversation API answered HTTP {response.status}"
                    )
                try:
                    payload = await response.json(content_type=None)
                except ValueError as error:
                    # What an expired service token usually looks like.
                    raise LoginRejected(
                        "conversation API did not answer with JSON"
                    ) from error
        except TimeoutError as error:
            raise SpeakerError("conversation API did not answer in 15 s") from error
        if not isinstance(payload, dict) or payload.get("code") != 0:
            refusal = f"conversation API refused the request: {payload}"
            if isinstance(payload, dict) and payload.get("code") in (401, 403):
                raise LoginRejected(refusal)
            raise SpeakerError(refusal)
        data = payload.get("data")
        if not data:
            return []
        return json.loads(data).get("records") or []

    async def _recover(self, error: Exception) -> None:
        """Wait before the next poll; renew the login when Xiaomi refused it."""
        self._failures += 1
        self.last_error = str(error) or type(error).__name__
        log.warning(
            "Listening failed (%d in a row): %s", self._failures, self.last_error
        )
        rejected = isinstance(error, LoginRejected)
        # A refused token is renewed at once, but only once per run of failures:
        # a network that is down says nothing about the login, and renewing over
        # and over would flood the account. During a long run it is tried again
        # now and then, in case a refusal hides behind some other error.
        blocked = bool(self.account.needs_person)
        if (
            (rejected and not self._renew_tried)
            # While the login waits for a person, asking costs nothing (the
            # account only looks at the token file), and it is how a newly
            # copied token file gets noticed.
            or (rejected and blocked)
            or self._failures % RENEW_EVERY == 0
        ):
            self._renew_tried = True
            taken_up = self.account.taken_up
            if await self._renew():
                if self.account.taken_up != taken_up:
                    # Nothing was asked of Xiaomi: a new token file was taken
                    # up. It has not had a renewal of its own yet.
                    self._renew_tried = False
                return  # poll again right away with the new token
            if self.account.unreachable:
                # The renewal never got an answer, which says nothing about the
                # login: try it again at the next refused poll.
                self._renew_tried = False
        if rejected and self.account.needs_person:
            # Only a person can fix this (a new login). The account refuses
            # further attempts without asking Xiaomi, so wait calmly and say
            # what to do.
            help_text = self._login_help(error)
            if help_text != self.last_error:
                log.error(help_text)
            self.last_error = help_text
            await asyncio.sleep(60.0 * self.backoff)
            return
        await asyncio.sleep(min(15.0, 2.0 ** min(self._failures, 4)) * self.backoff)

    async def _renew(self) -> bool:
        """Get a fresh service token. A failure leaves the current one in place."""
        try:
            # Bounded, because the account is locked meanwhile and speaking,
            # muting and wake-up all wait for it.
            return bool(await asyncio.wait_for(self.account.login("micoapi"), 30.0))
        except TimeoutError:
            self.account.unreachable = "no answer within 30 seconds"
            log.warning("Renewing the Xiaomi login failed: no answer from Xiaomi")
            return False
        except Exception as error:  # never let the listener die
            reason = str(error) or type(error).__name__
            log.warning("Renewing the Xiaomi login failed: %s", reason)
            return False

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
        code = await self.miio.miot_action(self.did, (siid, aiid), args)
        if code != 0:
            unknown = (
                ""
                if self.hardware in MIOT_ACTIONS
                else f" Model {self.hardware} may use other action ids."
            )
            raise SpeakerError(
                f"The speaker refused action {action} (code {code}).{unknown}"
            )

    async def say(self, text: str) -> bool:
        text = for_speech(text)
        if not text:
            # A link, marks, dots or an emoji: nothing a voice can say.
            return False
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
        return True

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
        problem = self.last_error
        if not problem and self.account is not None and self.account.needs_person:
            # Hearing may still work on the old token while renewals are
            # refused; the owner should learn of it before that token ends.
            problem = self._login_help(Exception(self.account.needs_person))
        return {
            "speaker": self.device.get("name", ""),
            "hardware": self.hardware,
            "mi_did": self.did,
            "heard": self.heard,
            "last_poll_ms": self.last_poll_ms,
            "last_error": problem,
        }


#: Answers of the built-in assistant that are words and nothing else.
SPOKEN_ANSWERS = ("TTS", "LLM")


def _native_answer(record: dict[str, Any]) -> str:
    for answer in record.get("answers") or []:
        for kind in ("tts", "llm"):
            text = (answer.get(kind) or {}).get("text")
            if text:
                return text
    return ""


def _native_action(record: dict[str, Any]) -> bool:
    """Whether the built-in assistant started to play something.

    A spoken answer is one entry of type TTS or LLM. Music comes as a spoken
    line and an audio entry (as other software for this history reads it;
    `xiaobrain check` prints the types it sees on a real speaker). Only an
    audio entry counts: an entry of some other kind, such as a card on a
    speaker with a screen, says nothing about playing.
    """
    return any(
        "AUDIO" in str(answer.get("type", "")).upper()
        for answer in record.get("answers") or []
        if isinstance(answer, dict)
    )
