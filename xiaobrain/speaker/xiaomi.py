"""A Xiaomi AI speaker, reached entirely through the owner's Xiaomi cloud account.

Nothing runs on the speaker and nothing has to be on its network: hearing is a
poll of the account's conversation history, speaking is a cloud call that makes
the speaker read text aloud. That is what lets this run on any internet host.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import errno
import hashlib
import json
import logging
import os
import re
import time
from collections import deque
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

import miservice
from aiohttp import ClientError, ClientSession, ClientTimeout
from miservice import MiIOService, MiNAService, MiTokenStore
from miservice.miaccount import ACCOUNT_BASE, UA_OTP, parse_resp
from yarl import URL

from xiaobrain.config import Settings
from xiaobrain.speaker.base import Speaker, SpeakerError, Utterance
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
#: The action that opens the microphone, as the mi-gpt project collected them
#: from owners of each model (S12A is taken to be like S12). Running the wake
#: word as a spoken command, the other way, is accepted by a real S12A and
#: shows up in the history, but it stays silent and does not listen.
WAKE_ACTIONS = {
    "S12": "5-3",
    "S12A": "5-3",
    "LX06": "5-3",
    "LX5A": "5-3",
    "LX05A": "5-3",
    "L06A": "5-2",
    "LX01": "5-2",
    "LX04": "5-2",
    "L05B": "5-1",
    "L05C": "5-1",
    "L15A": "7-1",
    "L17A": "7-1",
    "X6A": "7-1",
    "X08E": "7-1",
    "X10A": "7-1",
}
#: A speaker that did not answer the cloud in time ("远程控制超时").
DEVICE_TIMEOUT = "3012"
#: How long to wait for the answer to a text-to-speech call. It holds the
#: account meanwhile, which every other request waits for.
SPEAK_TIMEOUT = 8.0
#: After the microphone was re-opened a follow-up is likely: for this long the
#: history is read this often, to cut the built-in answer off sooner.
FOLLOW_UP_LIKELY = 20.0
FOLLOW_UP_POLL = 0.2
#: A look at the history takes a fraction of a second. One that hangs (seen
#: twice in a row from a server in Singapore) must not leave us deaf for long.
POLL_TIMEOUT = 6.0
#: During a long run of failed polls, try a renewal every this many failures.
RENEW_EVERY = 20
#: Models that ignore the cloud text-to-speech call and need the MIoT action.
COMMAND_TTS_MODELS = frozenset({"LX04", "X10A", "L05B", "L05C"})


#: How the client names itself to api.io.mi.com. The name built into miservice
#: 3.0.1 is of an app version Xiaomi no longer serves: every request there is
#: answered -127 "client withdraw" (seen on a real S12A). This is the one
#: miservice itself uses since its pull request 68, which is not released yet.
UA_MIIO = (
    "iOS-18.5-9.6.603-iPhone12,3--D7744744F7AF32F0544445285880DD63E47D9BE9-"
    "8816080-84A3F44E137B71AE-iPhone"
)
#: What to do when Xiaomi answers the request for a verification code with these.
_CODE_NOT_SENT = {
    20024: "; that was too many requests, so wait some minutes and try again",
    87001: (
        "; it wants a picture puzzle solved first, which cannot be done here. "
        "Wait an hour or so and try again from your home network"
    ),
}


class LoginRejected(SpeakerError):
    """Xiaomi no longer accepts the service token."""

    #: The token the refused request was sent with. By the time the refusal
    #: is dealt with, another one may be held (a file was taken up meanwhile).
    token: Any = None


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
    except OSError as error:
        with suppress(OSError):
            os.unlink(temporary)
        if error.errno in (errno.ENOSPC, errno.EDQUOT, errno.EIO):
            # No room, or a disk that fails: writing in place would empty the
            # file that is there and then fail as well.
            raise
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w") as f:
            f.write(text)


def _is_login(token: Any) -> bool:
    """Whether a token file's content is a login: it has the account identity."""
    return isinstance(token, dict) and all(key in token for key in PASS_TOKEN_KEYS)


def _holds_login(path: str | Path) -> bool:
    """Whether the token file at ``path`` holds a login. One that is there but
    empty, or cut short on its way, does not: nothing can start from it."""
    try:
        return _is_login(json.loads(Path(path).read_text(encoding="utf-8")))
    except (FileNotFoundError, ValueError):
        return False
    except OSError:
        return True  # there, but not readable here: left to whoever can


def _as_saved(token: Any) -> Any:
    """``token`` as it reads back from the file (JSON has lists, not tuples)."""
    return json.loads(json.dumps(token))


def _identity(token: dict | None) -> tuple:
    """Who a login is: the device it was made as, the user and the passToken."""
    return tuple((token or {}).get(key) for key in PASS_TOKEN_KEYS)


def _replace_if(path: str, expected: dict | None, token: dict) -> str:
    """Write ``token`` if the file still holds ``expected`` (None: no file).

    Reading, comparing and writing happen in one go in a worker thread, so a
    file that someone copies in meanwhile is not replaced by an older token.
    """
    try:
        with open(path, encoding="utf-8") as f:
            current = json.load(f)
    except FileNotFoundError:
        current = None
    except (OSError, ValueError):
        return "not ours"  # unreadable, or half of a copy that is under way
    if current != expected:
        return "not ours"
    if current != token:
        _write_private(path, json.dumps(token, indent=2))
    return "ours"


class KeepingTokenStore(MiTokenStore):
    """A token file that keeps the account identity through failed requests.

    The upstream client erases the whole token when a request is rejected and
    whenever a login attempt fails, even for a network hiccup. It then logs in as
    a brand-new device, which makes Xiaomi ask for a verification code that an
    unattended host cannot enter. Here "erase" drops only what was rejected: the
    device id and passToken always stay, so the next attempt renews silently.

    What the account holds in memory is what counts; the file is its copy on
    disk. The copy is brought up to date while the file is ours, which is to
    say while it still holds what this process last read or wrote. A file that
    is gone, or holds something else, is left as it is and the login goes on
    from memory (``kept``): the identity is never lost, and a file someone
    has just copied here is never replaced by an older token.
    """

    #: The service whose token was just rejected. Only that entry is dropped;
    #: without it every service token goes and the identity is all that is kept.
    rejected: str | None = None
    #: What the account holds, noted before each call into the upstream
    #: client, which forgets it before it asks for the erase.
    holding: dict | None = None
    #: What the file held when this process last read or wrote it. When it
    #: holds anything else, someone else put that there.
    disk: dict | None = None
    #: `status()` of the file when it was last read to see whether it is new.
    looked_at: tuple[int, ...] | None | bool = False
    #: The token to go on with when the file does not hold it: after an erase,
    #: when the file cannot be written, when it is gone or is not ours. The
    #: upstream client reads the token again after every rejected request, so
    #: it has to be served from here.
    kept: dict | None = None
    #: Set while a login is under way. What upstream erases then is forgotten
    #: in memory only: a login that failed says nothing about the tokens there
    #: were, and they are put back (`keep`).
    in_login = False
    _warned = False
    _warned_not_a_login = False

    def __init__(self, token_path: str) -> None:
        super().__init__(token_path)
        #: Service tokens that Xiaomi has rejected, by service. A file that
        #: brings nothing but these brings nothing.
        self.dead: dict[str, list] = {}
        #: Service tokens refused once since they last worked. One refusal
        #: may be an odd answer; the second makes a token dead.
        self.doubted: dict[str, list] = {}
        #: The service token that Xiaomi last accepted, by service.
        self.accepted: dict[str, Any] = {}

    async def load_token(self) -> dict | None:
        if self.kept is not None:
            return dict(self.kept)
        found = await self.on_disk()
        if _is_login(found) and (self.disk is None or found == self.disk):
            return found
        if _is_login(found):
            # Someone else's file, which the account has not taken up yet
            # (`take_new_file` decides that, and lifts a block when it does).
            return dict(self.disk)
        if found is not None and not self._warned_not_a_login:
            # A service token without the identity it belongs to cannot be
            # used; the upstream client would fail on it with a KeyError.
            log.warning(
                "The token file at %s is not a Xiaomi login; ignoring it.",
                self.token_path,
            )
            self._warned_not_a_login = True
        if self.disk:
            # The file is gone or is not a login: on with the one there was.
            self.kept = dict(self.disk)
            return dict(self.kept)
        return None

    async def on_disk(self) -> Any:
        """What the file itself holds, whoever wrote it."""
        return await super().load_token()

    def status(self) -> tuple[int, ...] | None:
        """Changes whenever the file is written, replaced or given to another
        owner; cheap to ask."""
        try:
            found = os.stat(self.token_path)
        except OSError:
            return None
        return found.st_ino, found.st_size, found.st_mtime_ns, found.st_ctime_ns

    def adopt(self, token: dict | None) -> None:
        """Note what the file holds now, as read or as put there by someone."""
        self.disk = _as_saved(token) if token else None
        self.kept = None

    def note_dead(self, service: str, value: Any) -> None:
        """Xiaomi rejected this service token; it is not worth taking again."""
        if value is None:
            return
        seen = self.dead.setdefault(service, [])
        value = _as_saved(value)
        if self.accepted.get(service) == value:
            del self.accepted[service]
        if value not in seen:
            seen.append(value)
            del seen[:-8]

    def is_dead(self, service: str, value: Any) -> bool:
        return _as_saved(value) in self.dead.get(service, ())

    def works(self, service: str, value: Any) -> bool:
        return value is not None and self.accepted.get(service) == _as_saved(value)

    def refused(self, service: str, value: Any, final: bool = False) -> bool:
        """Xiaomi refused this service token. Whether it is dead now: after
        the second refusal with no success in between, or after one that
        leaves no doubt (``final``)."""
        if value is None:
            return False
        saved = _as_saved(value)
        doubted = self.doubted.setdefault(service, [])
        if not final and saved not in doubted:
            doubted.append(saved)
            del doubted[:-8]
            return self.is_dead(service, value)
        if saved in doubted:
            doubted.remove(saved)
        self.note_dead(service, value)
        return True

    def proven(self, service: str, value: Any) -> None:
        """This service token has just worked: nothing is held against it."""
        saved = _as_saved(value)
        self.accepted[service] = saved
        for marked in (self.doubted, self.dead):
            if saved in marked.get(service, ()):
                marked[service].remove(saved)

    async def save_token(self, token: dict | None = None) -> None:
        """Write a new login, or (without ``token``) forget what was rejected."""
        if token:
            await self._write(token)  # a login that worked is always written
            return
        held = self.holding or self.kept or self.disk
        if not _is_login(held):
            return  # no login was held: there is nothing to keep or to cut
        if self.rejected:
            # A request of the upstream client was answered with 401, which
            # leaves no doubt, and its retry must not find this token again.
            self.refused(self.rejected, held.get(self.rejected), final=True)
            reduced = {k: v for k, v in held.items() if k != self.rejected}
        else:
            reduced = {key: held[key] for key in PASS_TOKEN_KEYS}
        self.kept = self.holding = reduced
        if not self.in_login:
            await self._write_if_ours(reduced)

    async def keep(self, token: dict) -> None:
        """Go on with ``token``: after a login that failed, which says nothing
        about the tokens there were, or when the file brought nothing new."""
        self.kept = self.holding = dict(token)
        await self._write_if_ours(token)

    async def _write_if_ours(self, token: dict) -> None:
        saved = _as_saved(token)
        loop = asyncio.get_running_loop()
        try:
            outcome = await loop.run_in_executor(
                None, _replace_if, self.token_path, self.disk, saved
            )
        except OSError as error:
            self._could_not_save(error)
            return
        if outcome == "ours":
            self.disk, self.kept = saved, None

    async def _write(self, token: dict) -> None:
        saved = _as_saved(token)
        # Right whatever becomes of the write (it may be cancelled half-way).
        self.kept = self.holding = dict(token)
        text = json.dumps(saved, indent=2)
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(None, _write_private, self.token_path, text)
        except OSError as error:
            self._could_not_save(error)
            return
        self.disk, self.kept = saved, None

    def _could_not_save(self, error: OSError) -> None:
        # The login still works, from memory; it is lost at the next restart.
        if not self._warned:
            log.warning(
                "Could not save the Xiaomi login to %s: %s", self.token_path, error
            )
        self._warned = True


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
        #: How a person is asked for the verification code; None: nobody can be.
        self._ask_for_code = self.otp_callback
        if self._ask_for_code:
            self.otp_callback = self._code_from_person
        #: Why the login now needs a person (wrong password, expired login,
        #: verification code). Empty while trying again can still help.
        self.needs_person = ""
        #: The logins (identities) Xiaomi would not renew from here. One of
        #: them copied here again is no reason to ask once more.
        self._refused: list[tuple] = []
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

    @property
    def held(self) -> dict | None:
        """The token as it stands, also at the moment a request has just had
        part of it rejected and upstream holds nothing (the poll does not
        wait for requests, and its own token is as good as it was)."""
        store = self.token_store
        return self.token or store.kept or store.holding or store.disk

    def unblock(self) -> None:
        """Allow logins again, after new credentials were given."""
        self.needs_person = ""
        self._refused.clear()

    def _brings_something(self, found: dict, held: dict) -> bool:
        """Whether a token file holds anything this process does not have.

        Another login does, unless it is one Xiaomi already refused to renew.
        So does a service token that is neither the one held nor one Xiaomi
        has rejected: a login renewed at home keeps its passToken and comes
        with fresh service tokens.
        """
        identity = _identity(found)
        if identity != _identity(held) and identity not in self._refused:
            return True
        dead = self.token_store.dead
        return any(
            _as_saved(value) != _as_saved(held.get(service))
            and _as_saved(value) not in dead.get(service, ())
            for service, value in found.items()
            if service not in PASS_TOKEN_KEYS
        )

    async def take_new_file(self, held: dict | None = None) -> bool:
        """Take up a token file that someone else has put in place.

        This is the one place that decides whether the file is somebody
        else's: a login made on another computer and copied here, or made by
        `xiaobrain login` next to a running service. It is asked before the
        token is used or written anywhere, so a new file is never overwritten
        with an old token and never waits for the old one to fail first.
        ``held`` is what this process has when memory was just emptied; it is
        brought up to date when the file fills a gap in it.
        """
        store = self.token_store
        status = store.status()
        if status == store.looked_at:
            return False  # the file has not been touched since the last look
        found = await store.on_disk()
        store.looked_at = status
        if not _is_login(found) or (found == store.disk and store.kept is None):
            return False  # gone, half-copied, not a login, or our own
        given, held = held, held or self.held
        if not held:
            store.adopt(found)  # the first look of a process that has nothing
            self.token = dict(found)
            store.holding = dict(found)
            self.taken_up += 1
            self.needs_person = ""
            return True
        news = self._brings_something(found, held)
        if news and _identity(found) != _identity(held):
            token = dict(found)  # another login: all of it
        else:
            # The same login, or one Xiaomi has already refused to renew that
            # comes with nothing new: what is held stays, service by service.
            token = dict(held)
            same_user = found.get("userId") == held.get("userId")
            for service, theirs in found.items():
                if service in PASS_TOKEN_KEYS or not same_user:
                    continue
                ours = held.get(service)
                if not store.is_dead(service, theirs) or not store.works(service, ours):
                    # The file is trusted: a login renewed at home comes with
                    # fresh service tokens. Only a token Xiaomi has rejected
                    # does not replace one that works. One that is held and
                    # has not worked may be the wrong file's, and the refusal
                    # an odd answer: then a person who puts the right file
                    # there again gets another try with it.
                    token[service] = theirs
        store.disk = _as_saved(found)
        if news:
            self.token = token
            store.holding = dict(token)
            self.taken_up += 1
            self.needs_person = ""
            log.info("Using the new Xiaomi token file at %s", store.token_path)
        elif given is not None:
            given.update(token)  # the caller puts this back itself
        elif self.token is not None:
            self.token = token
        # The file is ours from here on, and is brought in line with memory:
        # a copy of what this process has, or of what Xiaomi has refused, is
        # no reason to ask Xiaomi again.
        await store.keep(token)
        return news

    def holds(self, service: str, token: Any) -> bool:
        """Whether ``token`` (its serviceToken) is the one held for ``service``."""
        held = (self.held or {}).get(service)
        return held is not None and token is not None and held[1] == token[1]

    def token_refused(self, service: str, refused: Any) -> bool:
        """Xiaomi refused the token ``refused`` for ``service`` outside a
        request of the upstream client (the poll). False when another token
        is held by now (a file was taken up, or a request renewed the login):
        the refusal then says nothing about the one that is held."""
        if not self.holds(service, refused):
            return False
        self.token_store.refused(service, self.held[service])
        return True

    def token_worked(self, service: str, service_token: str) -> None:
        """A request outside the upstream client (the poll) was answered."""
        held = (self.held or {}).get(service)
        if held is not None and held[1] == service_token:
            self.token_store.proven(service, held)

    async def refresh(self) -> bool:
        """`take_new_file` for callers that are not inside a request."""
        store = self.token_store
        if store.status() == store.looked_at:
            # Nothing new, which is nearly always: do not wait for a request
            # that is under way (it holds the account for its whole duration).
            return False
        async with self._exclusive():
            return await self.take_new_file()

    async def _remember(self) -> None:
        store = self.token_store
        if self.token is None and store:
            self.token = await store.load_token()
            if self.token and store.disk is None and store.kept is None:
                store.adopt(self.token)  # read for the first time
        store.holding = dict(self.token) if self.token else None

    async def mi_request(self, sid, url, data, headers, relogin=True):
        async with self._exclusive():
            await self.take_new_file()
            await self._remember()
            store = self.token_store
            store.rejected = sid
            if sid == "xiaomiio":
                headers = {**headers, "User-Agent": UA_MIIO}
            try:
                answer = await super().mi_request(sid, url, data, headers, relogin)
            finally:
                store.rejected = None
            if self.token and sid in self.token:
                store.proven(sid, self.token[sid])
            return answer

    async def login(self, sid, fresh=False, instead_of=None):
        """Log in for ``sid``. ``fresh`` asks Xiaomi even when a token file that
        has just been taken up already holds a token for it."""
        async with self._exclusive():
            taken = await self.take_new_file()
            if instead_of is not None:
                # Replaced while this call waited for the account.
                held = (self.held or {}).get(sid)
                if held is not None and held[1] != instead_of[1]:
                    return True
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
            store = self.token_store
            before = dict(self.token) if self.token else None
            self.unreachable = ""
            self._login_error = None
            store.in_login = True
            try:
                succeeded = await super().login(sid)
            except BaseException:
                self.token = before  # cancelled half-way: as if never tried
                raise
            finally:
                store.in_login = False
            if succeeded:
                self._refused.clear()
                return True
            # Upstream quotes Xiaomi's whole answer when a field is missing,
            # and that answer holds the passToken.
            reason = str(self._login_error or "")
            if reason.startswith("Login response missing"):
                self._login_error = reason.partition(": {")[0]
            if await self.take_new_file(before):
                # A new file arrived while Xiaomi was being asked; it stays.
                return sid in (self.token or {})
            if before:
                # Upstream forgot everything, but a failed login says nothing
                # about the tokens there were. (A token Xiaomi rejected is
                # already gone at this point.)
                self.token = before
                await store.keep(before)
            if self.needs_person and _is_login(before):
                # This login is not renewed from here; only another one, or
                # service tokens Xiaomi has not seen yet, lift the block.
                refused = [i for i in self._refused if i != _identity(before)]
                self._refused = [*refused[-7:], _identity(before)]
            return False

    async def _serviceLogin(self, uri, data=None):
        if uri == "serviceLoginAuth2" and not (self.username and self.password):
            # The saved login is no longer accepted and there is no password to
            # fall back on. Posting an empty one would only count as a failed
            # login against the account.
            self.needs_person = (
                "the saved Xiaomi login has expired"
                if (self.token or {}).get("passToken")
                else "there is no Xiaomi login to renew (the token file holds none)"
            )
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

    async def _code_from_person(self, method: str) -> str:
        """The verification code. For one that comes by email, Xiaomi has to be
        told to send it first: the upstream client does that for a text message
        only, and would wait for an email that was never sent."""
        if method == "Email":
            async with self.request(
                f"{ACCOUNT_BASE}/identity/auth/sendEmailTicket"
                f"?_dc={int(time.time() * 1000)}",
                "POST",
                data={"_flag": "8", "retry": "0", "icode": "", "_json": "true"},
                headers={"User-Agent": UA_OTP},
                cookies={"deviceId": self.token["deviceId"]},
            ) as response:
                raw, status = await response.read(), response.status
            try:
                answer = parse_resp(raw)
            except ValueError:
                answer = {}
            if answer.get("code") != 0:
                code = answer.get("code", f"HTTP {status}")
                why = answer.get("tips") or answer.get("desc") or answer.get("reason")
                hint = _CODE_NOT_SENT.get(code, "")
                raise Exception(
                    f"Xiaomi did not send the email with the verification code "
                    f"(code {code}{f', {why}' if why else ''}){hint}"
                )
        return await self._ask_for_code(method)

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
    saved = _holds_login(path)
    if saved and applied == digest:
        return False
    try:
        token = decode_token(encoded)
    except SpeakerError as error:
        if not saved:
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
        #: `account.taken_up` as last seen by `_recover`.
        self._taken_seen = 0
        #: Polls Xiaomi refused since the last good one.
        self._refusals = 0
        #: Until when the history is read more often (monotonic).
        self._eager_until = 0.0
        #: The volume to go back to while it is turned down (`idle_volume`).
        self._volume: int | None = None
        #: Scales the waits while the speaker talks; tests set it near zero.
        self.pace = 1.0
        #: Whether to check that what was to be said was really played.
        self.watch = True
        #: Whether this speaker was ever seen to report that it is playing.
        self._tells = False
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

    async def wait_to_connect(self, seconds: float) -> None:
        """Wait, but not past the arrival of a new token file. When a login has
        run out that file is all the service is waiting for, and its owner,
        who has just put it there, is watching."""
        before = self._to_go_on_with()
        while seconds > 0:
            step = min(1.0, seconds)
            await asyncio.sleep(step)
            seconds -= step
            if self.account is not None:
                await self.account.refresh()
            if self._to_go_on_with() != before:
                return

    def _to_go_on_with(self) -> Any:
        """Differs when the next try has another login, or another token for
        hearing, to work with than the last one had."""
        if self.account is None:  # there was nothing at all to log in with
            return _holds_login(self.settings.token_path)
        return self.account.taken_up, (self.account.held or {}).get("micoapi")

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
            self._failures = self._refusals = 0
            self._renew_tried = False
            self.last_error = ""
            self.last_poll_ms = int(time.time() * 1000)
            self._accept(records)
            if not self._pending:
                elapsed = time.monotonic() - started
                interval = self.settings.poll_interval
                if time.monotonic() < self._eager_until:
                    interval = min(interval, FOLLOW_UP_POLL)
                await asyncio.sleep(max(0.0, interval - elapsed))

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
        token = self.account.held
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
        await self.account.refresh()
        cookies = self._cookies()
        try:
            records = await self._ask_for_records(url, cookies)
        except LoginRejected as error:
            # As a service token is kept: (ssecurity, serviceToken).
            error.token = ("", cookies["serviceToken"])
            raise
        self.account.token_worked("micoapi", cookies["serviceToken"])
        return records

    async def _ask_for_records(
        self, url: str, cookies: dict[str, str]
    ) -> list[dict[str, Any]]:
        try:
            async with self.session.get(
                url, cookies=cookies, timeout=ClientTimeout(total=POLL_TIMEOUT)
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
            raise SpeakerError(
                f"conversation API did not answer in {POLL_TIMEOUT:g} s"
            ) from error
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
        rejected = isinstance(error, LoginRejected)
        refused = getattr(error, "token", None)
        if refused is not None and not self.account.token_refused("micoapi", refused):
            # The refusal was for a token that has been replaced since: poll
            # again with the one that is held now.
            return
        if (
            rejected
            and refused is None
            and not (self.account.held or {}).get("micoapi")
        ):
            refused = ("", None)  # nothing was held: any token is news
        self._failures += 1
        self._refusals += rejected
        self.last_error = str(error) or type(error).__name__
        log.warning(
            "Listening failed (%d in a row): %s", self._failures, self.last_error
        )
        if self.account.taken_up != self._taken_seen:
            # A token file was taken up since the last failure, by the poll or
            # by a request to the speaker. Should Xiaomi refuse its token too,
            # that is a first refusal and gets a renewal of its own.
            self._taken_seen = self.account.taken_up
            self._renew_tried = False
        # A refused token is renewed at once, but only once per run of failures:
        # a network that is down says nothing about the login, and renewing over
        # and over would flood the account. During a long run it is tried again
        # now and then, in case a refusal hides behind some other error.
        blocked = bool(self.account.needs_person)
        if (
            (rejected and not self._renew_tried)
            # While the login waits for a person, asking costs nothing: the
            # account only looks at the token file.
            or (rejected and blocked)
            or self._failures % RENEW_EVERY == 0
        ):
            self._renew_tried = True
            if await self._renew(refused):
                return  # poll again right away with the new token
            if self.account.unreachable:
                # The renewal never got an answer, which says nothing about the
                # login: try it again at the next refused poll.
                self._renew_tried = False
        held = (self.account.held or {}).get("micoapi")
        if rejected and self.account.needs_person and (self._refusals >= 2 or not held):
            # Only a person can fix this (a new login). The account refuses
            # further attempts without asking Xiaomi, so wait calmly and say
            # what to do. Not after one refusal that follows a good poll: on a
            # host that cannot renew, the token it has may be perfectly fine
            # and the answer just an odd one.
            help_text = self._login_help(error)
            if help_text != self.last_error:
                log.error(help_text)
            self.last_error = help_text
            await self.wait_to_connect(60.0 * self.backoff)
            return
        await asyncio.sleep(min(15.0, 2.0 ** min(self._failures, 4)) * self.backoff)

    async def _renew(self, refused: Any = None) -> bool:
        """Get a fresh service token in place of ``refused``. A failure leaves
        the current one in place."""
        try:
            # Bounded, because the account is locked meanwhile and speaking,
            # muting and wake-up all wait for it.
            login = self.account.login("micoapi", instead_of=refused)
            return bool(await asyncio.wait_for(login, 30.0))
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
        try:
            code = await self.miio.miot_action(self.did, (siid, aiid), args)
        except Exception as error:
            if "client withdraw" in str(error):
                raise SpeakerError(
                    "Xiaomi no longer accepts device commands from this program's "
                    'version of the client (code -127, "client withdraw"); '
                    "waiting does not help, look for an update of xiaobrain"
                ) from error
            raise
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
        await self.unhush()
        expected = speech_seconds(text) * self.pace
        for attempt in range(2):
            began = time.monotonic()
            if self._tts_by_command:
                await self._action(self._actions[0], [text])
            else:
                await self._speak(text)
            if not self.watch:
                await asyncio.sleep(expected)
                while await self.is_playing():
                    await asyncio.sleep(0.3 * self.pace)
                return True
            played = await self._followed(began, expected)
            if played is None or played >= min(expected * 0.35, 8.0 * self.pace):
                return True
            log.warning(
                "The speaker played %.1f s of an answer of about %.0f s%s",
                played / self.pace,
                expected / self.pace,
                "; saying it once more" if attempt == 0 else "",
            )
        raise SpeakerError(
            "The speaker accepted the answer twice but did not read it out. "
            f"Xiaomi may have refused the text. It began: {text[:60]!r}"
        )

    async def _followed(self, began: float, expected: float) -> float | None:
        """Wait until the speaker has finished; how long it talked, or None
        when it does not tell.

        A text-to-speech call that is accepted is not always heard: the
        built-in answer can go on in its place, or the text is dropped.
        """
        started = None
        idle = 0
        while True:
            playing = await self._playing_now()
            now = time.monotonic()
            if playing:
                started, idle = started or now, 0
            elif playing is False:
                idle += 1
            if started is None:
                if not self._tells:
                    # It may never report that it talks: go by the estimate.
                    if now - began >= expected:
                        return None
                elif now - began >= 5.0 * self.pace:
                    return 0.0
            elif idle >= 2:  # one alone may be the gap between two sentences
                return now - started
            if now - began >= expected * 2 + 15.0 * self.pace:
                return None
            await asyncio.sleep(0.5 * self.pace)

    async def _speak(self, text: str) -> None:
        """The cloud text-to-speech call, once more when there was no answer.

        No answer does not mean it was not heard. A real speaker often says a
        long text while the cloud reports that it did not answer in time
        (3012), or gives no answer at all for half a minute.
        """
        for attempt in range(3):
            try:
                call = self.mina.text_to_speech(self.device_id, text)
                if await asyncio.wait_for(call, SPEAK_TIMEOUT):
                    return
            except (TimeoutError, ClientError, OSError) as error:
                problem = str(error) or "no answer"
            except Exception as error:
                if DEVICE_TIMEOUT not in str(error):
                    raise
                problem = "the speaker did not answer in time"
            else:
                raise SpeakerError("The speaker refused the text-to-speech request.")
            for _ in range(6):  # it begins to talk a second or two after the call
                if await self.is_playing():
                    log.info("Speaking, although the call failed: %s", problem)
                    return  # do not say it twice
                await asyncio.sleep(0.5 * self.pace)
            log.info("The call to speak failed (%s); trying once more", problem)
        raise SpeakerError(
            "The speaker does not answer Xiaomi's cloud; is its Wi-Fi all right?"
        )

    async def _playing_now(self) -> bool | None:
        """None when the speaker could not be asked."""
        try:
            status = await self.mina.player_get_status(self.device_id)
        except Exception as error:
            log.debug("Could not read the playback status: %s", error)
            return None
        playing = (status or {}).get("status") == 1
        self._tells = self._tells or playing
        return playing

    async def is_playing(self) -> bool:
        return bool(await self._playing_now())

    async def interrupt(self) -> None:
        # Without asking first whether it is playing: from a host far from
        # China that question alone lets the built-in answer talk on.
        try:
            await self.mina.player_pause(self.device_id)
        except Exception as error:
            log.debug("Could not pause the speaker: %s", error)

    @property
    def wake_way(self) -> str:
        """`action` or `command`, see `Settings.wake_via`."""
        if self.settings.wake_via == "auto":
            return "action" if self.hardware in WAKE_ACTIONS else "command"
        return self.settings.wake_via

    # --- volume ---------------------------------------------------------
    async def hush(self) -> None:
        level = self.settings.idle_volume
        if not level or self._volume is not None:
            return
        # Kept on disk: after a crash the speaker is still turned down, and
        # that must not be taken for the owner's own setting.
        kept = Path(self.settings.data_dir) / "speaker-volume"
        try:
            await asyncio.sleep(1.5 * self.pace)  # the chime is to be heard
            status = await self.mina.player_get_status(self.device_id) or {}
            volume = int(status.get("volume") or 0)
            if status.get("status") == 1 or volume <= 0:
                return  # music, or a speaker that does not tell its volume
            if volume <= level:
                volume = int(kept.read_text()) if kept.exists() else 0
                if volume <= level:
                    return  # the owner likes it this quiet
            kept.write_text(str(volume))
            self._volume = volume
            await self.mina.player_set_volume(self.device_id, level)
        except Exception as error:
            log.debug("Could not turn the volume down: %s", error)

    async def unhush(self) -> None:
        if self._volume is None:
            return
        for _ in range(2):
            try:
                await self.mina.player_set_volume(self.device_id, self._volume)
            except Exception as error:
                log.warning("Could not turn the volume up again: %s", error)
            else:
                self._volume = None
                return

    async def wake(self, way: str = "") -> None:
        self._eager_until = time.monotonic() + FOLLOW_UP_LIKELY
        if (way or self.wake_way) == "action":
            await self._action(WAKE_ACTIONS.get(self.hardware, "5-3"), [])
        else:
            # Runs the wake word as if someone had said it.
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


#: "好的，为你播放…", at the start of what the built-in assistant said.
_ANNOUNCED = re.compile(r"^.{0,8}(为|给)(你|您|大家)(播放|放一?首)")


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
    `xiaobrain check` prints the types it sees on a real speaker). An entry of
    some other kind, such as a card on a speaker with a screen, says nothing
    about playing. A real S12A recorded a story it played as one LLM entry
    without any audio entry: "好的，为你播放讲个故事给你听". So an answer that
    announces it is playing something for you counts as well.
    """
    if _ANNOUNCED.search(_native_answer(record)):
        return True
    return any(
        "AUDIO" in str(answer.get("type", "")).upper()
        for answer in record.get("answers") or []
        if isinstance(answer, dict)
    )
