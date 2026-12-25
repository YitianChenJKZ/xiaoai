"""Command line for xiaobrain."""

from __future__ import annotations

import argparse
import asyncio
import getpass
import logging
import signal
import sys
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import Any

from xiaobrain.brain import Brain
from xiaobrain.config import Settings
from xiaobrain.documents import NotADocument, document_text
from xiaobrain.engine import Engine
from xiaobrain.llm import LLMError, get_llm
from xiaobrain.prompt import get_timezone
from xiaobrain.store import DocumentTooLarge, Store, now_ms


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xiaobrain",
        description="Let a Xiaomi AI speaker answer with Claude or OpenAI models.",
    )
    parser.add_argument("--config", help="YAML or JSON settings file")
    parser.add_argument("--data-dir", dest="data_dir", help="where memory is kept")
    parser.add_argument("--provider", choices=["claude", "openai"])
    parser.add_argument("--model")
    parser.add_argument("-v", "--verbose", action="store_true", default=None)
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("run", help="run the service: listen, answer, remember")
    login = commands.add_parser(
        "login", help="log in to Xiaomi (may ask for a verification code)"
    )
    login.add_argument(
        "--export",
        action="store_true",
        help="print the login token as one line for XIAOBRAIN_MI_TOKEN",
    )
    commands.add_parser(
        "check", help="try each part against the real speaker and model, and report"
    )
    commands.add_parser("devices", help="list the speakers on the account")
    commands.add_parser(
        "listen", help="print what the speaker hears, without answering"
    )
    say = commands.add_parser("say", help="make the speaker say something")
    say.add_argument("text")
    ask = commands.add_parser(
        "ask", help="ask the assistant by text, no speaker needed"
    )
    ask.add_argument("text")
    commands.add_parser("chat", help="talk to the assistant in the terminal")

    doc = commands.add_parser("doc", help="context documents the assistant can use")
    doc_commands = doc.add_subparsers(dest="action", required=True)
    doc_add = doc_commands.add_parser("add", help="upload a text or PDF file")
    doc_add.add_argument("path")
    doc_add.add_argument("--name", help="name to store it under (default: file name)")
    doc_commands.add_parser("list")
    doc_rm = doc_commands.add_parser("rm")
    doc_rm.add_argument("name")

    memory = commands.add_parser("memory", help="what the assistant remembers")
    memory_commands = memory.add_subparsers(dest="action", required=True)
    memory_commands.add_parser("list")
    memory_add = memory_commands.add_parser("add")
    memory_add.add_argument("text")
    memory_rm = memory_commands.add_parser("rm")
    memory_rm.add_argument("id", type=int)
    memory_commands.add_parser(
        "distill", help="turn finished conversations into memories now"
    )

    history = commands.add_parser("log", help="recent conversation")
    history.add_argument("-n", type=int, default=20)
    return parser


def load_settings(options: argparse.Namespace) -> Settings:
    overrides = {
        "data_dir": options.data_dir,
        "provider": options.provider,
        "model": options.model,
        "verbose": options.verbose,
    }
    return Settings.load(options.config, overrides)


def open_store(settings: Settings) -> Store:
    return Store(
        settings.db_path,
        settings.data_path / "transcripts",
        settings.data_path / "memory.md",
    )


def make_speaker(settings: Settings, interactive: bool = False) -> Any:
    """The speaker. Only ``interactive`` may ask for a verification code."""
    from xiaobrain.speaker.xiaomi import XiaomiSpeaker

    if not interactive:
        return XiaomiSpeaker(settings)
    from miservice.miaccount import otp_input

    return XiaomiSpeaker(settings, otp_callback=otp_input)


def _stamp(settings: Settings, ts_ms: int) -> str:
    when = datetime.fromtimestamp(ts_ms / 1000, get_timezone(settings))
    return f"{when:%Y-%m-%d %H:%M:%S}"


# --- commands that talk to the speaker ------------------------------------
async def cmd_run(settings: Settings) -> None:
    from xiaobrain.admin import create_app, start_admin

    store = open_store(settings)
    llm = get_llm(settings)
    brain = Brain(settings, store, llm)
    speaker = make_speaker(settings)
    engine = Engine(settings, store, brain, speaker)
    admin = None
    try:
        app = create_app(settings, store, brain, speaker, engine.status)
        try:
            admin = await start_admin(app, settings)
        except OSError as error:
            logging.getLogger("xiaobrain").warning("Admin page not started: %s", error)
        if not settings.admin_token:
            logging.getLogger("xiaobrain").info(
                "No admin_token set: the admin API is switched off."
            )
        await engine.run()
    finally:
        if admin:
            # A request still in flight must not hold up a host's shutdown.
            with suppress(TimeoutError):
                await asyncio.wait_for(admin.cleanup(), 3)
        await speaker.close()
        await llm.close()
        store.close()


def _ask_credentials() -> tuple[str, str]:
    try:
        account = input("Xiaomi account (phone, email or id): ").strip()
        password = getpass.getpass("Xiaomi password: ")
    except EOFError:
        raise ValueError(
            "`xiaobrain login` asks for your Xiaomi account and password, so it "
            "needs a terminal."
        ) from None
    if not account or not password:
        raise ValueError("Both the Xiaomi account and its password are needed.")
    return account, password


async def cmd_login(settings: Settings, export: bool) -> None:
    from xiaobrain.speaker.xiaomi import TOKEN_ENV, SpeakerError, export_token

    saved = Path(settings.token_path).exists()
    configured = bool(settings.account and settings.password)
    if not saved and not configured:
        settings.account, settings.password = _ask_credentials()
    speaker = make_speaker(settings, interactive=True)
    try:
        await speaker.connect()
        logged_in = await speaker.login()
        if not logged_in and speaker.account.needs_person and saved and not configured:
            # Xiaomi refused the saved login (a network problem would not get
            # here). Start over with the password; the device identity is kept.
            print("The saved Xiaomi login has expired; please log in again.")
            speaker.use_credentials(*_ask_credentials())
            logged_in = await speaker.login()
        if not logged_in:
            raise SpeakerError(speaker._login_help(Exception("login failed")))
        _print_devices(await speaker.devices())
        print(f"\nLogged in. Token saved to {settings.token_path}")
        if export:
            print(f"\nSet this as the secret {TOKEN_ENV} on the cloud host:\n")
            print(export_token(settings.token_path))
    finally:
        await speaker.close()


async def cmd_check(settings: Settings) -> bool:
    from xiaobrain.check import run_check

    speaker = make_speaker(settings)
    try:
        return await run_check(settings, speaker, lambda: get_llm(settings))
    finally:
        await speaker.close()


async def cmd_devices(settings: Settings) -> None:
    speaker = make_speaker(settings)
    try:
        await speaker.connect()
        _print_devices(await speaker.devices())
    finally:
        await speaker.close()


def _print_devices(devices: list[dict[str, Any]]) -> None:
    if not devices:
        print("No speakers on this account.")
    for device in devices:
        print(
            f"{device.get('name')}: hardware={device.get('hardware')} "
            f"mi_did={device.get('miotDID')} online={device.get('presence')}"
        )


async def cmd_say(settings: Settings, text: str) -> None:
    speaker = make_speaker(settings)
    try:
        await speaker.start()
        await speaker.say(text)
    finally:
        await speaker.close()


async def cmd_listen(settings: Settings) -> None:
    speaker = make_speaker(settings)
    try:
        await speaker.start()
        print("Listening. Say something to the speaker (Ctrl-C to stop).")
        while True:
            heard = await speaker.listen()
            print(f"{_stamp(settings, heard.ts_ms)} heard: {heard.text}")
            if heard.native_answer:
                print(f"    built-in answer: {heard.native_answer}")
    finally:
        await speaker.close()


# --- commands that only need the brain -------------------------------------
async def cmd_ask(settings: Settings, text: str) -> None:
    store = open_store(settings)
    llm = get_llm(settings)
    try:
        async for piece in Brain(settings, store, llm).reply(text, source="cli"):
            print(piece, end="", flush=True)
        print()
    finally:
        await llm.close()
        store.close()


async def cmd_chat(settings: Settings) -> None:
    from xiaobrain.speaker.console import ConsoleSpeaker

    settings.continuous = False
    settings.mute_native = False
    store = open_store(settings)
    llm = get_llm(settings)
    speaker = ConsoleSpeaker(settings.assistant_name)
    engine = Engine(settings, store, Brain(settings, store, llm), speaker)
    try:
        await speaker.start()
        while True:
            try:
                heard = await speaker.listen()
            except EOFError:
                break
            # One line at a time: unlike speech, typed or piped lines arrive
            # faster than answers, and must not talk over them.
            await engine.handle(heard)
            await engine.idle()
    finally:
        await engine._stop(engine._answer)
        await llm.close()
        store.close()


async def cmd_distill(settings: Settings) -> None:
    store = open_store(settings)
    llm = get_llm(settings)
    try:
        done = await Brain(settings, store, llm).consolidate_due(force=True)
        print(f"Distilled {done} conversation(s).")
        waiting = len(store.sessions_to_consolidate(now_ms() + 1))
        if waiting and settings.memory_enabled:
            print(f"{waiting} could not be distilled yet; the reason is logged above.")
        for memory in store.memories():
            print(f"[{memory.id}] {memory.text}")
    finally:
        await llm.close()
        store.close()


def cmd_doc(settings: Settings, options: argparse.Namespace) -> None:
    store = open_store(settings)
    try:
        if options.action == "add":
            path = Path(options.path)
            try:
                text = document_text(path.read_bytes())
            except NotADocument as error:
                raise SystemExit(f"{path}: {error}")
            doc = store.put_document(
                options.name or path.name, text, settings.document_token_budget
            )
            print(f"Stored {doc.name!r} (about {doc.est_tokens} tokens).")
        elif options.action == "list":
            documents = store.documents()
            for doc in documents:
                print(f"[{doc.id}] {doc.name}  ~{doc.est_tokens} tokens")
            used = sum(doc.est_tokens for doc in documents)
            print(f"{used} of {settings.document_token_budget} tokens used.")
        else:
            ident: int | str = (
                int(options.name) if options.name.isdigit() else options.name
            )
            print("Removed." if store.remove_document(ident) else "No such document.")
    finally:
        store.close()


def cmd_memory(settings: Settings, options: argparse.Namespace) -> None:
    store = open_store(settings)
    try:
        if options.action == "list":
            for memory in store.memories():
                print(f"[{memory.id}] ({memory.origin}) {memory.text}")
        elif options.action == "add":
            print(f"Saved as [{store.add_memory(options.text, 'manual')}].")
        else:
            print("Removed." if store.remove_memory(options.id) else "No such memory.")
    finally:
        store.close()


def cmd_log(settings: Settings, count: int) -> None:
    store = open_store(settings)
    try:
        for turn in store.recent_turns(count):
            who = "Person" if turn.role == "user" else settings.assistant_name
            cut = " [interrupted]" if turn.meta.get("interrupted") else ""
            print(f"{_stamp(settings, turn.ts_ms)} {who}: {turn.text}{cut}")
    finally:
        store.close()


def _run(coroutine: Any) -> Any:
    """Run until done; stop cleanly on Ctrl-C and on a host's SIGTERM."""

    async def main() -> Any:
        task = asyncio.ensure_future(coroutine)
        loop = asyncio.get_running_loop()
        with suppress(NotImplementedError):  # no signal handlers on Windows
            loop.add_signal_handler(signal.SIGTERM, task.cancel)
        with suppress(asyncio.CancelledError):
            return await task

    with suppress(KeyboardInterrupt):
        return asyncio.run(main())


def main(argv: list[str] | None = None) -> None:
    options = build_parser().parse_args(argv)
    try:
        settings = load_settings(options)
    except (ValueError, OSError) as error:
        raise SystemExit(f"Settings problem: {error}")
    logging.basicConfig(
        level=logging.DEBUG if settings.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if not settings.verbose:
        # The client logs a traceback for every failed login; xiaobrain reports
        # those failures itself, with what to do about them.
        logging.getLogger("miservice").setLevel(logging.CRITICAL)
        # One line per HTTP request is too much for a service that polls.
        for noisy in ("httpx", "httpx2", "httpcore", "httpcore2"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
    command = options.command
    try:
        if command == "run":
            _run(cmd_run(settings))
        elif command == "login":
            _run(cmd_login(settings, options.export))
        elif command == "check":
            if not _run(cmd_check(settings)):
                raise SystemExit(1)
        elif command == "devices":
            _run(cmd_devices(settings))
        elif command == "listen":
            _run(cmd_listen(settings))
        elif command == "say":
            _run(cmd_say(settings, options.text))
        elif command == "ask":
            _run(cmd_ask(settings, options.text))
        elif command == "chat":
            _run(cmd_chat(settings))
        elif command == "doc":
            cmd_doc(settings, options)
        elif command == "memory":
            if options.action == "distill":
                _run(cmd_distill(settings))
            else:
                cmd_memory(settings, options)
        elif command == "log":
            cmd_log(settings, options.n)
    except (LLMError, DocumentTooLarge, ValueError, OSError) as error:
        raise SystemExit(f"Error: {error}")
    except Exception as error:
        from xiaobrain.speaker.xiaomi import SpeakerError

        if isinstance(error, SpeakerError):
            raise SystemExit(f"Error: {error}")
        raise


if __name__ == "__main__":
    main(sys.argv[1:])
