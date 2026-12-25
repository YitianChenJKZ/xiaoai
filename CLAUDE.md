# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Two packages that make a Xiaomi AI speaker answer through an LLM without modifying the speaker. Both work the same basic way: poll the Xiaomi cloud for what was said to the speaker, ask a model, and make the speaker read the answer aloud.

- `xiaogpt/` is the upstream project (`yihong0618/xiaogpt`): runs on a machine on the home network, any provider via Republic, optional third-party TTS, no memory.
- `xiaobrain/` is new and self-contained: built to run unattended on a cloud host, Claude or OpenAI through their official SDKs, uploaded context documents, long-term memory in SQLite, an admin API. It does not import `xiaogpt` (importing `xiaogpt.utils` builds a large language-detection model, too heavy for a small host). User guide: `docs/xiaobrain.md`.

`README.md` documents `xiaogpt` and is written in Chinese; keep additions to it in Chinese. `xiaobrain` code, docs and logs are in English. In both packages the Chinese strings the speaker hears or says are functional, not cosmetic (wake word, trigger keywords, spoken notices).

## Commands

Managed with [PDM](https://pdm-project.org/) (CI pins `pdm[locked]==2.29.2` plus the `pdm-autoexport` plugin). Python 3.12–3.14.

```shell
pdm install --frozen-lockfile                 # locked deps + dev group (black) into .venv
pdm run black --check .                       # formatting gate in CI; `pdm run black .` to fix
pdm lock --check                              # CI fails if pdm.lock is out of sync with pyproject.toml
pdm run xiaogpt --help                        # CI smoke test of the entry point
pdm run python -m unittest discover -s tests -v                        # all tests (unittest, not pytest)
pdm run python -m unittest discover -s tests -p 'test_xiaobrain_*.py'  # xiaobrain only
pdm run python -m unittest discover -s tests -k test_proxy -v          # tests matching a name
pdm run python -m unittest tests.test_bot.ChatbotTests.test_proxy -v   # one xiaogpt test, from the repo root
pdm build                                     # sdist + wheel into dist/
```

CI runs the black, lock, `--help` and unittest steps on each Python version. There is no linter or type checker beyond black.

Tests are discovered with `-s tests`, so `tests/` is the import root: xiaobrain tests import helpers as `from fakes.micloud import ...`, which is why the dotted `tests.test_x.Class.method` form only works for test files that do not import `fakes`. Use `-p` / `-k` for the xiaobrain tests.

Neither app can be run for real here: both need a Xiaomi account and a physical speaker. `pdm run xiaobrain chat` and `pdm run xiaobrain ask "..."` exercise the brain without a speaker (they need model credentials). `pdm run xiaobrain check` (`xiaobrain/check.py`) is the guided self-test a person runs next to the real speaker; it probes the assumptions the fakes cannot confirm (playback status while speaking, pause, the wake-up record) and is the first thing to ask for when something does not work on real hardware.

### Dependencies and releases

- Change dependencies with `pdm add <pkg>` / `pdm remove <pkg>`, or edit `pyproject.toml` and run `pdm lock --update-reuse`. Plain `pdm lock` re-resolves and upgrades every dependency; use it only for a deliberate refresh. Commit `pyproject.toml`, `pdm.lock` and `requirements.txt` together.
- `requirements.txt` is written by the `pdm-autoexport` plugin when a command writes the lockfile; never edit it by hand. The plugin must be installed next to PDM (`pip install pdm-autoexport==0.2.0`, or `pdm install --plugins`); nothing in CI checks the file.
- `pdm.lock` ships to users: `pdm-build-locked` turns it into the `xiaogpt[locked]` extra, and the root `Dockerfile` installs with `--frozen-lockfile`.
- The version comes from git tags (`source = "scm"`); this repository has no tags. The workflows are inherited from upstream and hard-code its targets: any pushed tag runs `release.yaml` (PyPI project `xiaogpt`, Docker image `yihong0618/xiaogpt`), and non-PR CI runs push `yihong0618/xiaogpt:latest`. Do not push tags.
- The root `Dockerfile` is the xiaogpt image (`pdm install --no-self`, so its entry point is the root `xiaogpt.py`, not the console script). `deploy/Dockerfile` is the xiaobrain image and installs only `deploy/requirements.txt`, the packages xiaobrain itself imports; keep that file in step with xiaobrain's imports. `deploy/aws/template.yaml` (CloudFormation, checked with `cfn-lint`, never deployed from here), `fly.toml` (in the repository root, because flyctl resolves the Dockerfile path relative to that file) and `deploy/docker-compose.yml` are deployment examples for it. The admin page is plain HTTP, so every example keeps it behind HTTPS or on loopback; keep it that way.
- `.gitignore` ignores `*.json`, `*.sh`, `config/`, `xiao_config.yaml`, `xiaobrain.yaml` and `xiaobrain-data/`, so new files of those kinds are silently untracked.

## xiaobrain architecture

`xiaobrain.cli:main` (also `python -m xiaobrain`) loads `Settings` and wires `Store` → `get_llm()` → `Brain` → `XiaomiSpeaker` → `Engine`, plus the admin app, in `cmd_run`.

### Data flow of one question

1. `XiaomiSpeaker.listen()` polls the account's conversation history about once a second and returns each new record as an `Utterance`. The first poll only sets a baseline, so nothing said before startup is answered.
2. `Engine.route()` decides who answers: `ignore` (empty, or the bare wake word, which is also how the engine's own wake-up command shows up in the history), `native` (device, media, alarm and weather phrases matched by `settings.native_patterns`; the built-in assistant handles them), or `model`.
3. For `model`, `Engine._respond()` runs three things concurrently: a mute task that keeps pausing the built-in assistant until the model's first words are ready, a producer that streams `PendingReply.pieces()` into an `_Outbox`, and the speaking loop that takes merged pieces from the outbox and calls `speaker.say()`.
4. When done it calls `speaker.wake()` (if `continuous`) so a follow-up needs no wake word.

A reply must produce its first words within `reply_timeout`; silence, an error and a refusal all end in a short spoken apology (the mute task is stopped first, or it would cut the apology off). A question that ended that way is marked `unanswered` on its turn and left out of later requests.

Any new utterance that is not `ignore` cancels the answer task. `PendingReply.commit(heard)` then logs only the text whose `say()` had started and marks the turn `interrupted`. Producing and logging are separate on purpose: text is generated faster than it is spoken, so only the engine knows what was heard. `Brain.reply()` / `ask()` are the simple path (admin, CLI) that log everything produced.

### Brain, prompt and memory (`brain.py`, `prompt.py`, `store.py`)

- `Store` is one SQLite file: `utterances` (everything heard, with its route), `sessions` and `turns` (conversations with the model), `memories`, `documents`. It also appends a readable `transcripts/YYYY-MM-DD.md`.
- A session is a run of turns with gaps under `session_idle_minutes`. Only the current session's turns are replayed as messages. Older sessions reach the model through memory.
- `Brain.maintain()` (started by `Engine.run`) distills each session that has gone quiet: `llm.extract()` returns a `MemoryUpdate` (summary, add, update, remove) that is applied to `memories`, then the session is marked `consolidated` and `memory.md` is rewritten. A session that fails three times is parked until restart or a forced run.
- `build_system()` orders the system prompt from most to least stable so provider prompt caching works: block 1 is instructions + persona + documents, block 2 is memories + recent session summaries. Per-request data (the time) goes on each user message as a `[YYYY-MM-DD HH:MM Weekday]` tag rendered from the stored timestamp, so replays are byte-identical. Do not put anything volatile into the system blocks.
- Documents are sent whole on every request. `documents.document_text()` turns an upload into text (UTF-8 as is, a PDF through `pypdf`); `put_document()` refuses an upload over `document_token_budget` instead of truncating.

### Model backends (`llm/`)

`LLM` in `llm/base.py` has two operations: `stream(system_blocks, messages)` yielding text deltas, and `extract(system, prompt, pydantic_schema)`. Backends raise `LLMError` / `LLMRefused`; the engine turns both into a spoken apology.

- `llm/claude.py` uses the official `anthropic` SDK only: `messages.stream` with `cache_control` on the system blocks and at top level, `output_config.effort`, and `messages.parse(output_format=...)` for `extract`. For models in `FALLBACK_MODELS` it calls `client.beta.messages.stream` with the server-side-fallback beta and `fallbacks="default"`. Thinking is left at the model default (current models reject disabling it); latency is controlled with `effort`. History is replayed as plain text, so no thinking blocks are sent back.
- `llm/openai.py` uses the official `openai` SDK's Responses API (`responses.stream`, `responses.parse`).
- Keep each backend on its own provider's SDK. Do not route Claude through an OpenAI-compatible endpoint.
- This container exports `ANTHROPIC_BASE_URL` for its own use, and the Anthropic SDK reads it. Tests always pass `api_base` and `api_key` explicitly; a manual run against the real API from here needs `XIAOBRAIN_API_BASE=https://api.anthropic.com`.

### Xiaomi gateway (`speaker/xiaomi.py`)

Everything goes through the Xiaomi cloud with the owner's account, using the `miservice` package: `MiNAService` (device list, `text_to_speech`, playback status, pause) and `MiIOService` (MIoT actions, used for wake-up and for the models in `COMMAND_TTS_MODELS` that ignore the ubus TTS call). `MIOT_ACTIONS` maps a hardware model to its (say text, run text as a command) action ids.

Two local subclasses work around upstream `miservice==3.0.1` behaviour that would strand an unattended host, since a cloud host cannot enter a verification code. The rule they implement: **a service token is discarded only when Xiaomi rejected a request that used it; a failed renewal never loses anything.**

- Upstream erases the whole token when a request is rejected or a login attempt fails, then logs in as a new device. `KeepingTokenStore` always keeps `deviceId`/`userId`/`passToken` and drops only the rejected service's token (it must drop that one: keeping it reloads the stale token and the upstream retry fails). Writes are atomic, with an in-place fallback.
- `MiAccount` loads the saved token before every request and login, lets one task at a time touch the token (re-entrant, because upstream's retry calls back into it), and puts the previous token back unchanged when a login fails or is cancelled. It sets `needs_person` when Xiaomi rejects the password, wants a verification code, or the saved login expired with no password, and `unreachable` when a login attempt got no answer; `_login_help()` words the three cases differently. While `needs_person` is set, `login()` returns False without contacting Xiaomi until the token file holds a different passToken (each attempt would add a failed login or a text message to the account); the service's own rewrites of the file do not lift the block.
- `otp_callback` is always passed to the account, `None` included: the upstream default prompts on the terminal after having Xiaomi send a code. Only `xiaobrain login` passes a prompt.

`listen()` never raises for network or auth problems; `_recover()` is the one place that renews the login while listening. A refused token (HTTP 401/403, a non-JSON reply) is renewed at once, once per run of failures, and every `RENEW_EVERY` failures after that; a transport error is not a login problem and only waits (2, 4, 8, then 15 s). When only a person can fix the login it waits a minute at a time and re-reads the token file, which is how a newly copied token is picked up without a restart. All waits are multiplied by `XiaomiSpeaker.backoff` (tests set it small; assert real values by patching `asyncio.sleep` as `RecoveryTiming` does). After a gap longer than `stale_after` the baseline is taken again, so questions asked while deaf are not answered late. `bootstrap_token()` writes the token file from the `XIAOBRAIN_MI_TOKEN` secret (output of `xiaobrain login --export`) when there is none or when the secret changed. There is no "finished speaking" signal, so `say()` waits an estimated duration and then polls playback status.

### Settings and admin

- `Settings.load()` precedence: defaults < config file < `XIAOBRAIN_<FIELD>` environment (plus `MI_USER`/`MI_PASS`/`MI_DID`) < CLI overrides. The environment is read inside `load()`, never at import. An empty value, in a file or in the environment, means "not set". File values are type-checked and unknown keys are an error. A list from the environment is a JSON array or one item per line, never split on commas (regular expressions contain them); only `keywords` accepts a comma-separated line. `Settings._validate()` is where an operator's slip (time zone, regex, port, a key for the other provider) becomes a `ValueError` naming the setting, which the CLI prints as one line. A new setting needs a `Settings` field and an entry in `xiaobrain.yaml.example` and `docs/xiaobrain.md`.
- `admin.py` is an aiohttp app: `/healthz` and the page at `/` are open, everything under `/api/` needs `Authorization: Bearer <admin_token>` and is refused outright when no token is configured. The page lives in `admin_page.py` as a string so no package data is needed.

### Tests

`tests/fakes/micloud.py` is an in-process Xiaomi cloud (login with password and passToken, STS, MiNA ubus, signed MiIO actions, the conversation API) reached through `cloud.session()`, which resolves the real hostnames to a local server and refuses any other host. `tests/fakes/llm.py` has `FakeAnthropic` and `FakeOpenAI`, real HTTP servers the official SDKs talk to via `base_url`. `tests/test_xiaobrain_e2e.py` runs the real gateway, engine, brain, store and SDKs against them; prefer extending it over mocking internals. `XiaomiSpeaker.pace` and `.backoff` are multipliers that exist so tests can shrink the waits.

## xiaogpt architecture

Entry points (`xiaogpt.py`, `python -m xiaogpt`, the `xiaogpt` script) call `xiaogpt.cli:main`, which builds a `Config` and runs `MiGPT.run_forever()`. Only queries that start with a trigger keyword (`config.keyword`, default `帮我` / `请`; the prefix is stripped) go to the LLM, unless continuous-conversation mode is on.

### The polling loop (`xiaogpt/xiaogpt.py`)

`MiGPT` runs two coroutines that hand off through two primitives:

- `poll_latest_ask()` fetches `LATEST_ASK_API` about once a second. `_get_last_query()` accepts a record only if its `time` is newer than `last_timestamp`, and pushes it into `last_record`, an `asyncio.Queue(1)`.
- `run_forever()` consumes `last_record` and handles one query at a time.
- `polling_event` gates the poller. `run_forever()` sets it while waiting and clears it while handling a query. The poller checks it only after each fetch, so it makes at most one more request and then parks. In streaming mode `ask_gpt()` sets it again and stops pulling from the LLM once any newer record is queued (any utterance, not only LLM questions); text already handed to the TTS is still spoken.
- The poller task is never awaited. An exception escaping `poll_latest_ask()` (for example `_retry()` when a re-login is refused) ends polling silently while `run_forever()` keeps waiting. Keep code in the poller exception-safe.

`mute_xiaoai` makes both the poller and the main loop pause the built-in answer; without it the main loop sleeps 8 seconds. `in_conversation` sends every query to the LLM and re-wakes the speaker after each answer.

### Xiaomi account layer

`MiGPT` identifies the speaker three ways: `config.hardware` (model name, used in the polling URL and to pick the command pair from `HARDWARE_COMMAND_DICT`), `device_id` (MiNA `deviceID`, for playback and the polling cookie) and `config.mi_did` (MIoT did, for commands). `_init_data_hardware()` matches on `miotDID` when `mi_did` is set (no fallback to `hardware`), otherwise on `hardware`. With `--cookie` the device lookup is skipped and the cookie authenticates only the conversation poll; playback still logs in lazily from the token file or account and password, and `mi_did` is not auto-resolved.

The local `MiAccount` subclass keeps `deviceId`/`userId`/`passToken` across re-logins and backports an OTP phone-confirmation redirect. Tokens persist in `~/.mi.token` or `XIAOGPT_MI_TOKEN_PATH`. `tts` and `chatbot` are `cached_property` and are not rebuilt by `_retry()`.

### LLM and TTS layers

All LLM calls go through [Republic](https://getrepublic.org) in one `Chatbot` class (`bot.py`); `config.model` is a `provider:model` spec, and `xiaogpt/providers.py` is imported for its side effect of registering extra providers (currently `doubao`). With `openai:` and no `api_format`, Republic uses the Responses API; OpenAI-compatible services need `api_format: chat`, which is why `tests/test_bot.py` sets it. `config.gpt_options` are Republic `ChatOptions`, not raw request fields.

`MiGPT.tts` picks a `TTS` subclass from `config.tts`: `MiTTS` (built-in voice; waits an estimated duration, then polls status), `TetosFileTTS` (renders mp3 files and serves them from a local HTTP server thread) or `TetosLiveTTS` (`fish`, streamed). Because the speaker pulls audio from this process, the host must be reachable from the speaker's network (`XIAOGPT_HOSTNAME`, `XIAOGPT_PORT`). `MiGPT._normalize()` rewrites text for the speaker (spaces become `--`), and `utils.calculate_tts_elapse` counts those `--` as speaking time, so the two are coupled.

### Configuration (`config.py`, `cli.py`)

`Config` is a dataclass; precedence is CLI args > config file > dataclass defaults. This works only because `Config.from_options()` copies CLI values that are not `None` and whose `dest` is a dataclass field:

- A flag's `dest` must equal the field name and its argparse default must be `None`. Two existing violations: `--verbose` has `default=0`, so `verbose` in a config file is ignored; `--fish_api_key` / `--fish_voice_key` are not fields, so they are dropped (fish TTS only works through `tts_options` in a config file).
- `MI_USER`, `MI_PASS`, `MI_DID` and `XIAOGPT_MODEL` are read when `config.py` is imported and are only dataclass defaults, so any non-null value in a config file overrides them, including the empty strings in `xiao_config.yaml.example`. Exporting `XIAOGPT_MODEL` with a non-`openai` provider fails two tests in `tests/test_bot.py`.
- The `--tts` choices in `cli.py` and the `Literal` on `Config.tts` are separate lists, and neither is validated at runtime; `tetos.get_speaker()` decides.
- Backward-compatibility aliases live in `read_from_file()` (`openai_key`, `enable_edge_tts`), `cli.py` (`--openai_key`) and `__post_init__` (`gpt_options.model`); keep them working.

`tests/test_bot.py` builds a real `Chatbot` and patches only `httpx2.AsyncHTTPTransport.handle_async_request`; `tests/test_miservice.py` patches `miservice.MiAccount` internals. Both run offline.
