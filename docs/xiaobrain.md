# xiaobrain: Claude or ChatGPT as the voice of a Xiaomi AI speaker

Talk to your Xiaomi AI speaker and have Claude or an OpenAI model answer, with
documents you upload as context and a memory that carries over between
conversations. Nothing is installed on the speaker and no extra device sits in
your home.

## How it works

```
 you ──speech──▶ Xiaomi speaker ──▶ Xiaomi cloud ◀──poll── xiaobrain (cloud host)
                      ▲                    ▲                    │
                      └────── "say this" ──┴────────────────────┤
                                                                ▼
                                                    Claude / OpenAI API
                                               + your documents + memory (SQLite)
```

1. You say the wake word and speak as usual. The speaker's own speech
   recognition turns it into text, which appears in your Xiaomi account's
   conversation history.
2. xiaobrain watches that history through the Xiaomi cloud, using your own
   account the same way the Mi Home app does.
3. Unless it is a device command (lights, music, alarms, weather), xiaobrain
   stops the built-in assistant's answer, sends your question to the model
   together with your uploaded documents, long-term memory and the current
   conversation, and streams the reply.
4. The reply is spoken by the speaker, in one go when it is short. The microphone
   re-opens afterwards, so you can keep talking without the wake word.
5. Every exchange is logged. When a conversation goes quiet, the model distills
   it into long-term memories that are part of every later conversation.

Because both hearing and speaking go through the Xiaomi cloud, xiaobrain does
not need to be on your home network. It is one small process that can run on a
cloud host for a few dollars a month. That is the "no extra hardware" part: the
speaker's firmware cannot call a model by itself, so something has to run
somewhere, and a cloud host means it is not a box in your home.

### What to expect

- There is a delay of roughly two to four seconds: the cloud history is polled
  once a second, then the model starts answering. You may hear the first word
  or two of the built-in assistant before it is cut off.
- The voice is the speaker's own text-to-speech voice.
- The built-in assistant still handles lights, music, volume, alarms, timers
  and weather. Which phrases stay with it is configurable (`native_patterns`).
  When the wording is not recognised but the speaker has started to play
  something for it (a bare title, "再来一个" while music plays), xiaobrain
  leaves that alone as well, unless it was a request to tell or explain
  something ("讲个故事" is answered by the model). The log says so
  (`-> native (the speaker has started to play something for it)`), and
  `native_actions: false` switches this off.
- Right after the model told a story, a poem or a joke, "再来一个", "下一首",
  "换一个" and "继续" ask it for another one, for a minute or until something
  is said to the speaker itself.
- Talking over an answer stops it. The log records how much was actually spoken.
- When the model cannot answer (no credit, network trouble, a declined
  question, no reply within `reply_timeout`), the speaker says so briefly
  instead of staying silent.
- A question the provider declines is left out of what later questions are
  sent with, so it cannot get them declined too. After two in a row the
  conversation starts afresh; memory and the log keep everything.
- You pay for model API usage and for the cloud host.

## 1. Try it on your computer

Requires Python 3.12 or newer. With [PDM](https://pdm-project.org/):

```shell
pdm install
```

Or without PDM, in a virtual environment, installing only what xiaobrain needs.
In that case write `python -m xiaobrain` wherever this guide says
`pdm run xiaobrain`:

```shell
python3 -m venv .venv && source .venv/bin/activate && pip install -r deploy/requirements.txt
```

Log in to Xiaomi once. This may ask for a verification code sent to your phone
or email, which is why it is done on a computer with a terminal:

```shell
pdm run xiaobrain login
```

It lists your speakers and saves the login token to `xiaobrain-data/mi.token`.
If you have more than one speaker, put `mi_did` or `device_name` in the
settings (see `xiaobrain.yaml.example`).

Then let it test itself against your speaker and your model key. It needs model
credentials: `ant auth login` or `ANTHROPIC_API_KEY` for Claude
(ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart),
or `OPENAI_API_KEY` together with `--provider openai`.

```shell
pdm run xiaobrain check
```

It makes the speaker say a sentence, asks you to say two sentences to the
speaker, tries to silence the built-in answer and to re-open the microphone,
and asks the model for a reply. Each step reports `ok`, `check` (works, with a note) or
`FAILED` with what to do. The same parts can also be tried one at a time:

```shell
pdm run xiaobrain say "你好，我是 Claude"     # the speaker should say this
pdm run xiaobrain listen                      # say something; it should be printed
pdm run xiaobrain ask "用一句话介绍你自己"     # the model answers in the terminal
```

For OpenAI put `--provider openai` before the command:

```shell
pdm run xiaobrain --provider openai ask "用一句话介绍你自己"
```

Then run the whole thing and talk to the speaker:

```shell
pdm run xiaobrain run
```

`pdm run xiaobrain chat` runs the same loop in the terminal with typed text in
place of the speaker, which is handy for trying context and memory. Leaving it
(Ctrl-D) saves what was said to memory at once; with the speaker that happens
when a conversation has been quiet for `session_idle_minutes`.

## 2. Give it context and check its memory

```shell
pdm run xiaobrain doc add family-notes.md     # text (.txt .md .csv .json) or a PDF with selectable text
pdm run xiaobrain doc list
pdm run xiaobrain memory list                 # what it has learned so far
pdm run xiaobrain memory add "奶奶对花生过敏"
pdm run xiaobrain memory distill              # save memories from recent talk now
pdm run xiaobrain log                         # recent conversation
```

Uploaded documents are part of every request, up to `document_token_budget`,
so every question costs as much as the documents are long. Follow-up questions
within a few minutes are cheaper, because the provider caches the part of the
request that did not change. An upload that would exceed the budget is refused
with a message rather than cut short. A PDF needs selectable text (a scan has none). One that is only
protected against printing or copying is read; one that needs a password to
open is not. The admin page takes files up to 20 MB.

Everything is kept in `data_dir`:

| File | Content |
| --- | --- |
| `brain.sqlite3` | conversations, memories, documents, everything the speaker heard |
| `transcripts/YYYY-MM-DD.md` | a readable log of each day |
| `memory.md` | the current long-term memory, rewritten whenever it changes |
| `mi.token` | the Xiaomi login token |

The admin page offers the same from a browser (upload, memory, log, and a box
to ask by text). It is off until `admin_token` is set, to a random string of at
least 8 characters (leave it empty to keep the page off; a shorter one, or a
word like `off`, keeps it off too, and the sign-in says why). Open
`http://127.0.0.1:8080/` and enter the token.

## 3. Run it in the cloud

Any host that runs a Docker container continuously works. The image is built
from `deploy/Dockerfile`. Ready-made targets:

- **AWS**: `deploy/aws/` has a CloudFormation template for one small EC2
  instance with the secrets in SSM Parameter Store and no inbound port. Follow
  `deploy/aws/README.md`.
- **Fly.io**: `fly.toml` in the repository root; the commands are in its header.
- **Any server with Docker**: `deploy/docker-compose.yml`. It publishes the
  admin page on the server's loopback only; reach it with
  `ssh -L 8080:127.0.0.1:8080 your-server`.

The admin page speaks plain HTTP. Never publish its port to the internet as it
is: put it behind HTTPS (Fly does this), or keep it on loopback and use a tunnel
(the AWS and Compose examples do this).

Whatever the host, it needs three secrets:

| Secret | Value |
| --- | --- |
| `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` | the model API key |
| `XIAOBRAIN_MI_TOKEN` | output of `pdm run xiaobrain login --export` on your computer (one long line; the deployment examples show how to store it without pasting it into a terminal) |
| `XIAOBRAIN_ADMIN_TOKEN` | a long random string, the password of the admin page |

and persistent storage mounted at `/data`.

Why the token is exported from your computer: Xiaomi often blocks or challenges
logins from data-centre addresses, and a cloud host cannot enter a verification
code. A token created at home is renewed silently afterwards, and the host
never asks Xiaomi to send a code. If the login ever stops working, the admin
page status says so; run `xiaobrain login --export` at home again (it asks for
the password when the saved login has expired) and update the secret. The new
secret replaces the old token at the next start.

Where you can reach the data directory, copying a new `mi.token` over the old
one does the same without a restart: the service notices the file within a few
seconds and uses it, also while it waits for a login that works. The file you
put there is trusted, so an older copy put there by mistake stops the service
from hearing until the right one is back.

The host must stay on, because the service polls for speech all the time. The
examples are configured that way.

## Settings

All settings are optional and listed in `xiaobrain.yaml.example`. Each can be
given in a config file (`--config`), or as `XIAOBRAIN_<NAME>` in the
environment; the environment wins over the file, and an empty variable counts
as not set. A list setting in the environment is a JSON array or one item per
line; a value that starts with `[` is always read as a JSON array. `keywords`
may also be written on one line with commas between them (`,` `，` or `、`), in
the environment and in a file. In a YAML file a number stays as it was typed
(`mi_did: 0612` is the text `0612`). Put a value in quotes when it contains
` #`, which would start a comment, or starts with a character such as `&`,
`!`, `*`, `@`, `[` or `{`; for a password, a key or a token the program
refuses a `#` after the value, and a `&` or `!` in front of it, instead of
guessing.

To see what all of that adds up to, with secrets hidden:

```shell
pdm run xiaobrain settings
```

With `--check` it also tells whether `run` would start: whether a model key is
there, and whether `XIAOBRAIN_MI_TOKEN`, when set, is a complete login.

The ones that matter most:

| Setting | Meaning | Default |
| --- | --- | --- |
| `provider` | `claude` or `openai` | `claude` |
| `model` | model id | `claude-opus-5-6`, or `gpt-6.3-astra` for OpenAI |
| `effort` | reasoning effort; lower answers sooner. `default` leaves it to the provider | `low` for Claude |
| `max_tokens` | upper bound for one reply, thinking included | `8000` |
| `api_base` | address of a gateway in front of the provider | the provider's own |
| `assistant_name` | what the assistant calls itself | `Claude` / `ChatGPT` |
| `persona` | extra instructions, such as who lives in the home | |
| `mode` | `all`, or `keyword` to answer only after one of `keywords` | `all` |
| `native_patterns` | regular expressions for commands left to the speaker | device, media, alarm, weather phrases |
| `idle_volume` | 1 to 100: keep the speaker this quiet while it is not answering, so the start of the built-in answer is hardly heard; it is turned up again for every answer | `0` (off) |
| `native_actions` | leave wording that no pattern knows to the speaker when it has started to play something for it | `true` |
| `continuous` | re-open the microphone after each answer | `true` |
| `wake_via` | how: `action` (the wake-up action of the model), `command` (run the wake word), or `auto`; `xiaobrain check` tries both | `auto` |
| `session_idle_minutes` | a pause this long ends a conversation | `10` |
| `reply_timeout` | seconds to wait for the first words of a reply | `30` |
| `timezone` | zone for the time the model sees | host zone |

Notes on Claude: the default model `claude-opus-5-6` requires 30-day data
retention on your Anthropic organization. Requests opt in to Anthropic's
server-side fallback, so a question the model's safety classifiers decline is
retried on another Claude model, which then continues the answer; the same
goes for distilling memories. Set `fallbacks: false` to turn that off.

## Privacy

xiaobrain reads the conversation history of the speaker in your Xiaomi account
and stores what it hears, its answers and its memories in `data_dir` on the host
you choose. Questions routed to the model are sent to Anthropic or OpenAI with
your documents and memories. Everyone who talks to the speaker is covered by
this, so tell the people you live with.
