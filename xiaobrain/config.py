"""Settings for xiaobrain.

Precedence, lowest to highest: dataclass defaults, YAML/JSON config file,
environment variables, explicit overrides (CLI flags). Environment variables are
read when ``Settings.load`` runs, never at import time.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

PROVIDERS = ("claude", "openai")
MODES = ("all", "keyword")
TTS_ROUTES = ("auto", "ubus", "command")

DEFAULT_MODELS = {"claude": "claude-opus-5-6", "openai": "gpt-6.3-astra"}
DEFAULT_NAMES = {"claude": "Claude", "openai": "ChatGPT"}

# Things the speaker's own assistant does better than an LLM that cannot touch
# the home: device control, media transport, volume, alarms, timers, weather.
DEFAULT_NATIVE_PATTERNS = (
    r"^(请|帮我|麻烦)?(打开|关闭|关掉|关上|开启|启动|调高|调低|调到|调亮|调暗|设置|设定)",
    r"(音量|声音).{0,4}(大|小|高|低|调|百分)",
    r"^(请|帮我)?(播放|暂停|继续播放|停止播放|下一首|上一首|切歌|单曲循环|来一首|放一首|放首|我想听|我要听)",
    r"^(暂停|停止|停|别说了|闭嘴|安静|继续)$",
    r"(闹钟|定时|倒计时|计时器|提醒我)",
    r"(天气|气温|下雨|空气质量)",
    r"^(turn|switch) (on|off)\b",
    r"^(play|pause|stop|resume|next|previous)\b",
    r"\b(volume|alarm|timer|weather)\b",
)

# Mapped from a short environment variable name to a field, in addition to the
# generic XIAOBRAIN_<FIELD> form.
ENV_ALIASES = {
    "MI_USER": "account",
    "MI_PASS": "password",
    "MI_DID": "mi_did",
}

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off", ""}


@dataclass
class Settings:
    # --- Xiaomi account and speaker -------------------------------------
    account: str = ""
    password: str = ""
    #: Where the Xiaomi login token is kept. Defaults to ``<data_dir>/mi.token``.
    token_path: str = ""
    #: Speaker model, for example ``LX06``. Detected when the account has one speaker.
    hardware: str = ""
    #: MIoT device id, used to pick one speaker and for wake-up commands.
    mi_did: str = ""
    #: Pick the speaker by (part of) its name in the Mi Home app.
    device_name: str = ""
    #: How to make the speaker talk: ``ubus``, ``command`` (MIoT), or ``auto``.
    tts_via: str = "auto"
    poll_interval: float = 1.0
    wake_word: str = "小爱同学"

    # --- model ----------------------------------------------------------
    provider: str = "claude"
    model: str = ""
    #: Left empty, the provider SDK resolves credentials from its own environment
    #: variables (``ANTHROPIC_API_KEY`` / ``OPENAI_API_KEY``).
    api_key: str = ""
    api_base: str = ""
    #: Reasoning effort. ``None`` means the provider default chosen in ``__post_init__``.
    effort: str | None = None
    max_tokens: int = 8000
    #: Model used for memory consolidation. Defaults to ``model``.
    memory_model: str = ""
    #: Ask the API to retry a declined request on another model (Claude only).
    fallbacks: bool = True
    #: The name the assistant uses for itself when it speaks.
    assistant_name: str = ""
    #: Extra instructions appended to the built-in voice-assistant prompt.
    persona: str = ""
    #: IANA time zone for the timestamps shown to the model, e.g. ``Europe/London``.
    timezone: str = ""

    # --- routing --------------------------------------------------------
    #: ``all``: every utterance goes to the model except native commands.
    #: ``keyword``: only utterances that start with one of ``keywords``.
    mode: str = "all"
    keywords: list[str] = field(default_factory=lambda: ["请问", "请", "帮我"])
    native_patterns: list[str] = field(
        default_factory=lambda: list(DEFAULT_NATIVE_PATTERNS)
    )
    #: Re-open the microphone after each answer so follow-ups need no wake word.
    continuous: bool = True
    #: Stop the speaker's own answer as soon as the model takes the question.
    mute_native: bool = True

    # --- memory and context ---------------------------------------------
    data_dir: str = "./xiaobrain-data"
    session_idle_minutes: float = 10.0
    #: Messages of the current session replayed to the model.
    history_messages: int = 40
    memory_enabled: bool = True
    max_memories: int = 200
    recent_summaries: int = 5
    #: Upper bound for all uploaded documents together (estimated tokens).
    document_token_budget: int = 150_000

    # --- admin API ------------------------------------------------------
    admin_host: str = "127.0.0.1"
    admin_port: int = 8080
    admin_token: str = ""

    verbose: bool = False

    def __post_init__(self) -> None:
        if self.provider not in PROVIDERS:
            raise ValueError(
                f"provider must be one of {PROVIDERS}, got {self.provider!r}"
            )
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.tts_via not in TTS_ROUTES:
            raise ValueError(
                f"tts_via must be one of {TTS_ROUTES}, got {self.tts_via!r}"
            )
        if not self.model:
            self.model = DEFAULT_MODELS.get(self.provider, "")
        if not self.model:
            raise ValueError(
                f"`model` is required for provider {self.provider!r}; "
                "set it in the config file or XIAOBRAIN_MODEL"
            )
        if self.effort is None:
            # Current Claude models always think; low effort keeps a spoken
            # reply quick. Other providers keep their own default.
            self.effort = "low" if self.provider == "claude" else ""
        if not self.assistant_name:
            self.assistant_name = DEFAULT_NAMES[self.provider]
        if isinstance(self.keywords, str):
            self.keywords = [self.keywords]
        self.keywords = [k for k in self.keywords if k]
        if self.mode == "keyword" and not self.keywords:
            raise ValueError("mode `keyword` needs at least one entry in `keywords`")
        if not self.token_path:
            self.token_path = str(Path(self.data_dir) / "mi.token")

    @property
    def data_path(self) -> Path:
        return Path(self.data_dir)

    @property
    def db_path(self) -> Path:
        return self.data_path / "brain.sqlite3"

    @classmethod
    def load(
        cls,
        config_path: str | os.PathLike[str] | None = None,
        overrides: dict[str, Any] | None = None,
        env: dict[str, str] | None = None,
    ) -> Settings:
        env = dict(os.environ) if env is None else env
        types = {f.name: f.type for f in fields(cls)}
        values: dict[str, Any] = {}
        config_path = config_path or env.get("XIAOBRAIN_CONFIG")
        if config_path:
            values.update(cls._read_file(config_path, types))
        for key, name in ENV_ALIASES.items():
            if env.get(key):
                values[name] = env[key]
        for name, kind in types.items():
            raw = env.get(f"XIAOBRAIN_{name.upper()}")
            if raw is not None:
                values[name] = _coerce(name, str(kind), raw)
        for name, value in (overrides or {}).items():
            if value is None:
                continue
            if name not in types:
                raise ValueError(f"unknown setting {name!r}")
            values[name] = value
        return cls(**values)

    @staticmethod
    def _read_file(config_path: str | os.PathLike[str], types: dict[str, Any]) -> dict:
        path = Path(config_path)
        with path.open("rb") as f:
            data = json.load(f) if path.suffix == ".json" else yaml.safe_load(f)
        if data is None:
            return {}
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a mapping of settings")
        unknown = sorted(set(data) - set(types))
        if unknown:
            raise ValueError(f"{path}: unknown settings {unknown}")
        # A key left empty in the file means "not set here".
        return {
            key: _check(path, key, str(types[key]), value)
            for key, value in data.items()
            if value is not None and value != ""
        }


def _check(path: Path, name: str, kind: str, value: Any) -> Any:
    """Reject a file value of the wrong type instead of misreading it later.

    YAML turns an unquoted `off` into False and digits into a number, which
    matters for names, ids and tokens.
    """
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if "bool" in kind:
        if isinstance(value, bool):
            return value
    elif "list" in kind:
        items = value if isinstance(value, list) else [value]
        if all(isinstance(item, str) for item in items):
            return items
    elif "int" in kind:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    elif "float" in kind:
        if number:
            return float(value)
    elif isinstance(value, str):
        return value
    elif number:
        return str(value)  # an id or token made of digits
    raise ValueError(
        f"{path}: `{name}` has the wrong type ({value!r}); " "put text values in quotes"
    )


def _coerce(name: str, kind: str, raw: str) -> Any:
    if "bool" in kind:
        lowered = raw.strip().lower()
        if lowered in _TRUE:
            return True
        if lowered in _FALSE:
            return False
        raise ValueError(f"XIAOBRAIN_{name.upper()}: expected a boolean, got {raw!r}")
    if "list" in kind:
        return [part.strip() for part in raw.split(",") if part.strip()]
    if "int" in kind:
        return int(raw)
    if "float" in kind:
        return float(raw)
    return raw
