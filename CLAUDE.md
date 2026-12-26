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
XIAOBRAIN_SOAK=1 pdm run python -m unittest discover -s tests -p 'test_xiaobrain_soak.py'  # opt-in: random evenings, a few minutes
pdm run python -m unittest tests.test_bot.ChatbotTests.test_proxy -v   # one xiaogpt test, from the repo root
pdm build                                     # sdist + wheel into dist/
```

CI runs the black, lock, `--help` and unittest steps on each Python version. There is no linter or type checker beyond black.

Tests are discovered with `-s tests`, so `tests/` is the import root: xiaobrain tests import helpers as `from fakes.micloud import ...`, which is why the dotted `tests.test_x.Class.method` form only works for test files that do not import `fakes`. Use `-p` / `-k` for the xiaobrain tests.

Neither app can be run for real here: both need a Xiaomi account and a physical speaker. `pdm run xiaobrain chat` and `pdm run xiaobrain ask "..."` exercise the brain without a speaker (they need model credentials). `pdm run xiaobrain check` (`xiaobrain/check.py`) is the guided self-test a person runs next to the real speaker; it probes the assumptions the fakes cannot confirm (playback status while speaking, pause, the wake-up record) and is the first thing to ask for when something does not work on real hardware. `pdm run xiaobrain settings` prints the settings in effect with secrets hidden, and needs neither a speaker nor a key.

### Dependencies and releases

- Change dependencies with `pdm add <pkg>` / `pdm remove <pkg>`, or edit `pyproject.toml` and run `pdm lock --update-reuse`. Plain `pdm lock` re-resolves and upgrades every dependency; use it only for a deliberate refresh. Commit `pyproject.toml`, `pdm.lock` and `requirements.txt` together.
- `requirements.txt` is written by the `pdm-autoexport` plugin when a command writes the lockfile; never edit it by hand. The plugin must be installed next to PDM (`pip install pdm-autoexport==0.2.0`, or `pdm install --plugins`); nothing in CI checks the file.
- `pdm.lock` ships to users: `pdm-build-locked` turns it into the `xiaogpt[locked]` extra, and the root `Dockerfile` installs with `--frozen-lockfile`.
- The version comes from git tags (`source = "scm"`); this repository has no tags. The workflows are inherited from upstream and hard-code its targets: any pushed tag runs `release.yaml` (PyPI project `xiaogpt`, Docker image `yihong0618/xiaogpt`), and non-PR CI runs push `yihong0618/xiaogpt:latest`. Do not push tags.
- The root `Dockerfile` is the xiaogpt image (`pdm install --no-self`, so its entry point is the root `xiaogpt.py`, not the console script). `deploy/Dockerfile` is the xiaobrain image and installs only `deploy/requirements.txt`, the packages xiaobrain itself imports; keep that file in step with xiaobrain's imports. `deploy/aws/template.yaml` (CloudFormation, checked with `cfn-lint`, never deployed from here), `fly.toml` (in the repository root, because flyctl resolves the Dockerfile path relative to that file) and `deploy/docker-compose.yml` are deployment examples for it. The admin page is plain HTTP, so every example keeps it behind HTTPS or on loopback; keep it that way. `.dockerignore` keeps the virtual environment and xiaobrain's data and settings (the Xiaomi token, keys, conversations) out of every build context, because `fly deploy` uploads the whole directory; a new kind of local secret file belongs there as well as in `.gitignore`.
- The start script inside the AWS template is a shell script inside `Fn::Sub`: write a shell `${x}` as `${!x}`. It hands the Parameter Store values to Docker through its own environment (an `--env-file` cannot hold a value with a line break), checks them with `xiaobrain settings` in a throwaway container before replacing the running one, and starts the old container again if anything before that fails. The script also puts the data disk into `/etc/fstab`, and a drop-in makes `docker.service` require that mount: Docker starts a container again by itself when its daemon comes back (after a crash too, whatever the restart policy says in the documentation; checked with Docker 29), and it must find the data disk there, not the empty directory underneath. `tests/test_xiaobrain_deploy.py` renders the script as CloudFormation would and runs it with stand-in commands; run it after any change to the template.
- `.gitignore` ignores `*.json`, `*.sh`, `config/`, `xiao_config.yaml`, `xiaobrain.yaml` and `xiaobrain-data/`, so new files of those kinds are silently untracked.

## xiaobrain architecture

`xiaobrain.cli:main` (also `python -m xiaobrain`) loads `Settings` and wires `Store` → `get_llm()` → `Brain` → `XiaomiSpeaker` → `Engine`, plus the admin app, in `cmd_run`.

### Data flow of one question

1. `XiaomiSpeaker.listen()` polls the account's conversation history about once a second and returns each new record as an `Utterance`. The first poll only sets a baseline, so nothing said before startup is answered.
2. `Engine.route()` decides who answers: `ignore` (empty, or the bare wake word, which is also how the engine's own wake-up command shows up in the history), `native` (device, media, alarm and weather phrases matched by `settings.native_patterns`; the built-in assistant handles them), or `model`.
3. For `model`, `Engine._respond()` runs three things concurrently: a mute task that keeps pausing the built-in assistant until the model's first words are ready, a producer that streams `PendingReply.pieces()` into an `_Outbox`, and the speaking loop that takes merged pieces from the outbox and calls `speaker.say()`.
4. When done it calls `speaker.wake()` (if `continuous`) so a follow-up needs no wake word.

A reply must produce its first words within `reply_timeout`; silence, an error and a refusal all end in a short spoken apology (the mute task is stopped first, or it would cut the apology off). A question that ended that way is marked `unanswered` on its turn and left out of later requests. `Speaker.say()` returns `False` when the text held nothing a voice can say (a link, marks, dots or an emoji: no letter or digit is left after `for_speech`); a reply made of nothing else counts as silence. Whether text is speakable is the speaker's decision, not the engine's: in `chat` a link is a fine answer.

A refusal needs more care than a failure, because a declined question that stays in the conversation gets every later request declined too. `PendingReply` remembers that its stream ended in `LLMRefused` even when the engine was cancelled before reading the error. `Brain._declined()` then marks every question the request carried in its final message (`unanswered: refused`), marks the exchanges cut short just before it `set_aside` (not replayed, still distilled), and after two refusals in a row sets the whole conversation so far aside. `build_messages` skips both marks; `consolidate` skips only `unanswered`.

Any new utterance that is not `ignore` cancels the answer task. `PendingReply.commit(heard)` then logs only the text whose `say()` had started and marks the turn `interrupted`. Producing and logging are separate on purpose: text is generated faster than it is spoken, so only the engine knows what was heard. `Brain.reply()` / `ask()` are the simple path (admin, CLI) that log everything produced.

`Engine.shutdown()` cancels the answer and whatever tasks it is given and waits for all of them, including a log entry still being written; callers close the store and the model client only after it. Do not stop tasks one after another with `_stop()` while the caller is being cancelled: `_settled()` passes the caller's cancellation on, so the second stop would be skipped.

The default `native_patterns` (`config.py`) decide what the built-in assistant keeps. A phrase sent to the model by mistake is worse than the reverse: the mute task pauses the music or the confirmation the built-in assistant just started. Open-ended device and volume patterns give way when a word of a question about the thing appears (`_COMMAND`: `_ABOUT` or a 吗); a polite request or a state check (`能把灯关了吗`, `灯关了吗`) is matched by patterns that cover the whole utterance (`_REQUEST`, `_POLITE`, `_TAG`), so that `关掉空调会更省电吗` stays a question. After an explicit play verb comes a title, which may contain anything (`播放十万个为什么`), so only a plain question gives way there (`_PLAY`); the bare `放…` pattern is the loosest and gives way to quantities and choices as well (`_PUT`: `放多少盐`). Phrases that are as natural after a joke or a story as after a song (`下一个`, `再来一个`, `换一个`, `换个故事`) stay with the model. `EngineTests.test_routing` holds about 200 phrases and `tests/routing_phrases.py` about 300 more from the third review round; extend them with every change.

Wording is not the only signal. `Utterance.native_action` is set by the gateway when the conversation record shows that the built-in assistant did more than speak (more than one answer, or one that is not of type TTS or LLM: playing music is a spoken line plus an audio entry, as other software for this history reads it). `Engine.handle()` then leaves an utterance that no pattern knew with the speaker (a bare title, `再来一个` while music plays), unless its wording is for the model anyway: a question word (`ASKING`) or a request to tell, explain or write something (`TELLING`, matched by shape, a verb of speaking plus a measure word, because a song may be called `说好不哭`). The built-in assistant answers `讲个故事` with a recording, and that request is the model's. The conversation is context too: while the model is answering and for `FOLLOW_UP_SECONDS` after it, what is said is taken as a follow-up to it (`再来一个` after its joke), until an utterance is routed to the speaker. None of this has been seen on a real speaker from here: `xiaobrain check` prints the answer types it finds, the log line of such an utterance gives the reason, and `native_actions: false` switches the signal off.

`handle()` yields once after creating the answer task, so the question is logged as a turn before anything can cancel it (two utterances that arrive in one poll are handled back to back). `_quiet()` ends the silencing before xiaobrain speaks and lets an attempt that is under way finish: at least one attempt is always completed first, however fast the model is.

### Brain, prompt and memory (`brain.py`, `prompt.py`, `store.py`)

- `Store` is one SQLite file: `utterances` (everything heard, with its route), `sessions` and `turns` (conversations with the model), `memories`, `documents`. It also appends a readable `transcripts/YYYY-MM-DD.md`.
- A session is a run of turns with gaps under `session_idle_minutes`. Only the current session's turns are replayed as messages. Older sessions reach the model through memory.
- `Brain.maintain()` (started by `Engine.run`, and by `chat`, which also distills when it ends) distills each session that has gone quiet: `llm.extract()` returns a `MemoryUpdate` (summary, add, update, remove) that is applied to `memories`, then the session is marked `consolidated` and `memory.md` is rewritten. A session that fails three times is parked until restart or a forced run. `Brain.distill()` is the same run with a report (`distilled`, `failed`, `in_use`, `memory_enabled`), so callers can tell a failure from a session left alone. A session with nothing answered is closed without asking the model, and a memory the owner changed or removed while the model was working is left as the owner made it.
- `build_system()` orders the system prompt from most to least stable so provider prompt caching works: block 1 is instructions + persona + documents, block 2 is memories + recent session summaries. Per-request data (the time) goes on each user message as a `[YYYY-MM-DD HH:MM Weekday]` tag rendered from the stored timestamp, so replays are byte-identical. Do not put anything volatile into the system blocks.
- Documents are sent whole on every request. `documents.document_text()` turns an upload into text (UTF-8 as is, a PDF through `pypdf`, including one that is encrypted but opens without a password); `put_document()` refuses an upload over `document_token_budget` instead of truncating. With `max_chars` (the admin upload passes four times the budget) text that is certainly over the budget is refused by its size, before megabytes are decoded and measured on the loop that listens to the speaker (`TooMuchText`).
- `text.py` runs on the loop that listens to the speaker, on text a model or an uploader chose. Keep every pattern in it bounded (`{1,300}`, no `\s*` across lines); `TextTests.test_cleaning_stays_quick_on_odd_text` holds the inputs that once took minutes.

### Model backends (`llm/`)

`LLM` in `llm/base.py` has two operations: `stream(system_blocks, messages)` yielding text deltas, and `extract(system, prompt, pydantic_schema)`. Backends raise `LLMError` / `LLMRefused`; the engine turns both into a spoken apology.

- `llm/claude.py` uses the official `anthropic` SDK only: `messages.stream` with `cache_control` on the system blocks and at top level and `output_config.effort`; for `extract`, `messages.create` with the schema as `output_config.format` (built with `anthropic.transform_schema`), so that the stop reason is looked at before the answer is validated: a request declined part way leaves half a JSON document, which is a refusal and not bad output. For models in `FALLBACK_MODELS` (the provider's documented list, dated variants included) both calls go through `client.beta.messages` with the server-side-fallback beta and `fallbacks="default"`. Thinking is left at the model default (current models reject disabling it); latency is controlled with `effort`. History is replayed as plain text, so no thinking blocks are sent back.
- When a fallback model takes over in mid-stream it continues from the text already sent: nothing is withdrawn, so every text delta is passed on and joined as it comes (https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback/server-side-fallback/responses). Withdrawn blocks (`incomplete`) exist only with Resumable Messages, which xiaobrain does not enable. The message then still names the model that began; `_served_by()` reads the last `fallback` block.
- Both backends report a 200 response that is not the API (a proxy's sign-in page, another protocol) as an `LLMError` that names `api_base`. The exception types this is recognised by (`NOT_THE_API`) could also be a bug in this code, so the traceback is logged.
- `llm/openai.py` uses the official `openai` SDK's Responses API (`responses.stream`, `responses.parse`).
- Keep each backend on its own provider's SDK. Do not route Claude through an OpenAI-compatible endpoint.
- This container exports `ANTHROPIC_BASE_URL` for its own use, and the Anthropic SDK reads it. Tests always pass `api_base` and `api_key` explicitly; a manual run against the real API from here needs `XIAOBRAIN_API_BASE=https://api.anthropic.com`.

### Xiaomi gateway (`speaker/xiaomi.py`)

Everything goes through the Xiaomi cloud with the owner's account, using the `miservice` package: `MiNAService` (device list, `text_to_speech`, playback status, pause) and `MiIOService` (MIoT actions, used for wake-up and for the models in `COMMAND_TTS_MODELS` that ignore the ubus TTS call). `MIOT_ACTIONS` maps a hardware model to its (say text, run text as a command) action ids.

Two local subclasses work around upstream `miservice==3.0.1` behaviour that would strand an unattended host, since a cloud host cannot enter a verification code. The rule they implement: **a service token is discarded only when Xiaomi rejected a request that used it; a failed renewal never loses anything.**

- Upstream erases the whole token when a request is rejected or a login attempt fails, then logs in as a new device. `KeepingTokenStore` always keeps `deviceId`/`userId`/`passToken` and drops only the rejected service's token (it must drop that one: keeping it reloads the stale token and the upstream retry fails). Writes are atomic, with an in-place fallback.
- `MiAccount` lets one task at a time touch the token (re-entrant, because upstream's retry calls back into it), and puts the previous token back unchanged when a login fails or is cancelled. It sets `needs_person` when Xiaomi rejects the password, wants a verification code, or the saved login expired with no password, and `unreachable` when a login attempt got no answer; `_login_help()` words the cases differently. While `needs_person` is set, `login()` returns False without contacting Xiaomi: each attempt would add a failed login or a text message to the account.
- `MiAccount.take_new_file()` is the one place that decides whether the token file is somebody else's (a login made on another computer and copied here, or `xiaobrain login` run next to the service). It is asked before the token is used or written anywhere: at the start of every request and login, before a failed login puts the old token back, and by the poll through `refresh()`. `KeepingTokenStore.disk` is what the file held when this process last read or wrote it; a file that holds anything else is taken up, its service tokens are used as they are, and the block is lifted. Any difference counts, not only the passToken (a login renewed at home keeps its passToken and brings fresh service tokens). A file that is missing, half-copied or not a login changes nothing, and a file a login was already refused with is not tried again. `store.status()` (inode, size, mtime) keeps the check to one `stat` per request.
- The store writes an older token (after a rejected request, or to put one back after a failed login: `save_token()` without a token, `keep()`) only while the file still holds what this process last read or wrote. A file that is gone, half-copied or hand-made is left as it is and the login goes on from memory (`_unsaved`), so the identity is not lost and nobody logs in as a new device; a login that succeeded is always written. `load_token()` never hands out content that is not a login (no identity): upstream would fail on it with a `KeyError`.
- A token that cannot be written (a read-only location) is kept by the store the same way and served from `load_token()`, because upstream reads the file again after every rejected request and would otherwise get the stale one back.
- `otp_callback` is always passed to the account, `None` included: the upstream default prompts on the terminal after having Xiaomi send a code. Only `xiaobrain login` passes a prompt.

`listen()` never raises for network or auth problems; `_recover()` is the one place that renews the login while listening. A refused token (HTTP 401/403, a non-JSON reply) is renewed at once, once per run of failures, and every `RENEW_EVERY` failures after that; a renewal that got no answer does not count as tried and is repeated at the next refused poll. A transport error is not a login problem and only waits (2, 4, 8, then 15 s). The speaker's own session bounds every request to Xiaomi at 30 s, since a hung one would hold the account lock. When only a person can fix the login it waits a minute at a time and re-reads the token file, which is how a newly copied token is picked up without a restart. All waits are multiplied by `XiaomiSpeaker.backoff` (tests set it small; assert real values by patching `asyncio.sleep` as `RecoveryTiming` does). After a gap longer than `stale_after` the baseline is taken again, so questions asked while deaf are not answered late. `bootstrap_token()` writes the token file from the `XIAOBRAIN_MI_TOKEN` secret (output of `xiaobrain login --export`) when there is none or when the secret changed; a secret that does not decode (cut short on its way) is an error only when there is no saved login to go on with. There is no "finished speaking" signal, so `say()` waits an estimated duration and then polls playback status.

### Settings and admin

- `Settings.load()` precedence: defaults < config file < `XIAOBRAIN_<FIELD>` environment (plus `MI_USER`/`MI_PASS`/`MI_DID`) < CLI overrides. The environment is read inside `load()`, never at import. An empty value, in a file or in the environment, means "not set". Unknown keys are an error. Text settings lose surrounding whitespace, except `password` and `persona`.
- A YAML file is read twice: with `yaml.safe_load` for the types and with `yaml.BaseLoader` for the text as it was typed. A text setting keeps the typed form (YAML's own guess turns `admin_token: 0612` into 394 and a phone number into a plain number), an unquoted `yes` or `off` for a text setting is refused rather than guessed, and a `#` after a password, key or token is refused, since YAML would silently cut the value there. A JSON file keeps its types.
- A list from the environment is a JSON array or one item per line, never split on commas (regular expressions contain them); only `keywords` accepts a comma-separated line. A value that starts with `[` is always read as a JSON array: a mistyped array taken for a pattern would be a character class that matches nearly everything.
- `Settings._validate()` is where an operator's slip (time zone, regex, port, a number out of range, a key for the other provider) becomes a `ValueError` naming the setting, which the CLI prints as one line. The admin token is the exception, on purpose: guesses are not slowed, so a token under 8 characters or a word that reads as a switch (`off`, `false`, `0`, from the file or the environment) must never open the API, but a slip there must not take the speaker off line either. `Settings.admin_token_problem` says what is wrong; the API then answers 403 with that reason, `run` logs a warning and `settings` shows it. The message is public, so it never repeats the value.
- `xiaobrain settings --check` goes as far as `run` does before it contacts anyone (builds the model client, decodes `XIAOBRAIN_MI_TOKEN`); the AWS start script uses it before replacing the container. The CLI's log formatter (`_NoPasswords`) leaves the user name and password out of any address in a log line, since `api_base` may carry them and `--verbose` logs every request.
- A new setting needs a `Settings` field and an entry in `xiaobrain.yaml.example` (a test checks that the example lists every field) and `docs/xiaobrain.md`.
- `admin.py` is an aiohttp app: `/healthz` and the page at `/` are open, everything under `/api/` needs `Authorization: Bearer <admin_token>` and is refused outright when no token is configured. The page lives in `admin_page.py` as a string so no package data is needed. `SERVER_OPTIONS` is how the server treats connections (no inflating of compressed bodies, a keep-alive limit); tests start their server with the same options. JSON bodies, uploads and each text field have their own size limits. `stop_admin()` waits for requests under way, cancels the ones that take too long and only then returns, because the caller closes the store next.

### Tests

`tests/fakes/micloud.py` is an in-process Xiaomi cloud (login with password and passToken, STS, MiNA ubus, signed MiIO actions, the conversation API) reached through `cloud.session()`, which resolves the real hostnames to a local server and refuses any other host. `cloud.distrusted_networks` with an `X-Network` header on a session models a host Xiaomi will not renew a login from, and `cloud.verification_code` makes a new device go through the verification-code steps of a first login (`confirm_phone_page` adds the page that has to be confirmed after it). The fake speaks plain HTTP, so a test of that page patches `xiaobrain.speaker.xiaomi.ACCOUNT_BASE` to the `http` origin. `tests/fakes/llm.py` has `FakeAnthropic` and `FakeOpenAI`, real HTTP servers the official SDKs talk to via `base_url`; a reply can also be the exact events to stream (`events`) or a body that is not the API at all (`raw`). `tests/test_xiaobrain_e2e.py` runs the real gateway, engine, brain, store and SDKs against them; prefer extending it over mocking internals. `tests/test_xiaobrain_soak.py` (skipped unless `XIAOBRAIN_SOAK=1`) drives the same set-up through seeded random evenings and checks what must always hold; run it after changes to the engine, the brain or the gateway. `XiaomiSpeaker.pace` and `.backoff` are multipliers that exist so tests can shrink the waits.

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
