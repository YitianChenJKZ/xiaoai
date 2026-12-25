"""SQLite store: everything the brain remembers lives here.

``utterances`` is the raw log of everything the speaker heard, ``turns`` the
conversation with the model grouped into ``sessions``, ``memories`` the
long-term facts distilled from sessions, and ``documents`` the uploaded context.
A plain-text transcript is also appended per day for people to read.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, tzinfo
from pathlib import Path
from typing import Any, Iterable

from xiaobrain.text import estimate_tokens

log = logging.getLogger("xiaobrain.store")

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_ms INTEGER NOT NULL,
    last_ms INTEGER NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    consolidated INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    ts_ms INTEGER NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    text TEXT NOT NULL,
    meta TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS turns_session ON turns(session_id, id);
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_ms INTEGER NOT NULL,
    updated_ms INTEGER NOT NULL,
    text TEXT NOT NULL,
    origin TEXT NOT NULL DEFAULT 'auto',
    source_session INTEGER,
    active INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    added_ms INTEGER NOT NULL,
    text TEXT NOT NULL,
    est_tokens INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS utterances (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms INTEGER NOT NULL,
    query TEXT NOT NULL,
    native_answer TEXT NOT NULL DEFAULT '',
    route TEXT NOT NULL,
    raw TEXT NOT NULL DEFAULT '{}'
);
"""


def now_ms() -> int:
    return int(time.time() * 1000)


class DocumentTooLarge(ValueError):
    """The upload would push the documents past the configured budget."""


@dataclass(frozen=True)
class Turn:
    id: int
    session_id: int
    ts_ms: int
    role: str
    text: str
    meta: dict[str, Any]


@dataclass(frozen=True)
class Memory:
    id: int
    text: str
    origin: str
    created_ms: int
    updated_ms: int


@dataclass(frozen=True)
class Document:
    id: int
    name: str
    added_ms: int
    text: str
    est_tokens: int


@dataclass(frozen=True)
class Session:
    id: int
    started_ms: int
    last_ms: int
    summary: str
    consolidated: bool


class Store:
    def __init__(
        self,
        path: str | Path,
        transcript_dir: str | Path | None = None,
        memory_file: str | Path | None = None,
    ):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)
        self.db.commit()
        self.transcript_dir = Path(transcript_dir) if transcript_dir else None
        if self.transcript_dir:
            self.transcript_dir.mkdir(parents=True, exist_ok=True)
        #: A readable copy of the memories, rewritten whenever they change.
        self.memory_file = Path(memory_file) if memory_file else None

    def close(self) -> None:
        self.db.close()

    # --- sessions and turns ---------------------------------------------
    def open_session(self, ts_ms: int, idle_ms: int) -> int:
        """Return the session ``ts_ms`` belongs to, starting a new one after a pause."""
        row = self.db.execute(
            "SELECT id, last_ms, consolidated FROM sessions ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row and not row["consolidated"] and ts_ms - row["last_ms"] <= idle_ms:
            return row["id"]
        cursor = self.db.execute(
            "INSERT INTO sessions (started_ms, last_ms) VALUES (?, ?)", (ts_ms, ts_ms)
        )
        self.db.commit()
        return int(cursor.lastrowid)

    def add_turn(
        self,
        session_id: int,
        role: str,
        text: str,
        ts_ms: int | None = None,
        meta: dict[str, Any] | None = None,
        *,
        label: str = "",
        tz: tzinfo | None = None,
    ) -> int:
        ts_ms = now_ms() if ts_ms is None else ts_ms
        cursor = self.db.execute(
            "INSERT INTO turns (session_id, ts_ms, role, text, meta) VALUES (?, ?, ?, ?, ?)",
            (session_id, ts_ms, role, text, json.dumps(meta or {}, ensure_ascii=False)),
        )
        self.db.execute(
            "UPDATE sessions SET last_ms = MAX(last_ms, ?) WHERE id = ?",
            (ts_ms, session_id),
        )
        self.db.commit()
        self._append_transcript(ts_ms, label or role, text, tz)
        return int(cursor.lastrowid)

    def mark_turn(self, turn_id: int, **meta: Any) -> None:
        """Add facts about a turn after the event, such as how it ended."""
        row = self.db.execute(
            "SELECT meta FROM turns WHERE id = ?", (turn_id,)
        ).fetchone()
        if row is None:
            return
        merged = {**json.loads(row["meta"]), **meta}
        self.db.execute(
            "UPDATE turns SET meta = ? WHERE id = ?",
            (json.dumps(merged, ensure_ascii=False), turn_id),
        )
        self.db.commit()

    def session_turns(self, session_id: int, limit: int | None = None) -> list[Turn]:
        rows = self.db.execute(
            "SELECT * FROM turns WHERE session_id = ? ORDER BY id DESC"
            + (" LIMIT ?" if limit else ""),
            (session_id, limit) if limit else (session_id,),
        ).fetchall()
        return [_turn(row) for row in reversed(rows)]

    def recent_turns(self, limit: int = 50) -> list[Turn]:
        rows = self.db.execute(
            "SELECT * FROM turns ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [_turn(row) for row in reversed(rows)]

    def get_session(self, session_id: int) -> Session | None:
        row = self.db.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        return _session(row) if row else None

    def sessions_to_consolidate(self, before_ms: int) -> list[Session]:
        """Sessions that went quiet before ``before_ms`` and are not distilled yet."""
        rows = self.db.execute(
            "SELECT * FROM sessions WHERE consolidated = 0 AND last_ms < ? ORDER BY id",
            (before_ms,),
        ).fetchall()
        return [_session(row) for row in rows]

    def finish_session(self, session_id: int, summary: str) -> None:
        self.db.execute(
            "UPDATE sessions SET summary = ?, consolidated = 1 WHERE id = ?",
            (summary, session_id),
        )
        self.db.commit()

    def recent_summaries(self, limit: int) -> list[Session]:
        rows = self.db.execute(
            "SELECT * FROM sessions WHERE consolidated = 1 AND summary != '' "
            "ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [_session(row) for row in reversed(rows)]

    # --- memories -------------------------------------------------------
    def memories(self) -> list[Memory]:
        rows = self.db.execute(
            "SELECT * FROM memories WHERE active = 1 ORDER BY id"
        ).fetchall()
        return [
            Memory(r["id"], r["text"], r["origin"], r["created_ms"], r["updated_ms"])
            for r in rows
        ]

    def add_memory(
        self, text: str, origin: str = "auto", source_session: int | None = None
    ) -> int:
        ts = now_ms()
        cursor = self.db.execute(
            "INSERT INTO memories (created_ms, updated_ms, text, origin, source_session) "
            "VALUES (?, ?, ?, ?, ?)",
            (ts, ts, text.strip(), origin, source_session),
        )
        self.db.commit()
        self._write_memory_file()
        return int(cursor.lastrowid)

    def update_memory(self, memory_id: int, text: str) -> bool:
        cursor = self.db.execute(
            "UPDATE memories SET text = ?, updated_ms = ? WHERE id = ? AND active = 1",
            (text.strip(), now_ms(), memory_id),
        )
        self.db.commit()
        self._write_memory_file()
        return cursor.rowcount > 0

    def remove_memory(self, memory_id: int) -> bool:
        cursor = self.db.execute(
            "UPDATE memories SET active = 0, updated_ms = ? WHERE id = ? AND active = 1",
            (now_ms(), memory_id),
        )
        self.db.commit()
        self._write_memory_file()
        return cursor.rowcount > 0

    # --- documents ------------------------------------------------------
    def documents(self) -> list[Document]:
        rows = self.db.execute("SELECT * FROM documents ORDER BY id").fetchall()
        return [
            Document(r["id"], r["name"], r["added_ms"], r["text"], r["est_tokens"])
            for r in rows
        ]

    def put_document(self, name: str, text: str, token_budget: int) -> Document:
        """Add or replace a document. Refuses rather than truncating when over budget."""
        name, text = name.strip(), text.strip()
        if not name or not text:
            raise ValueError("a document needs a name and some text")
        tokens = estimate_tokens(text)
        others = sum(d.est_tokens for d in self.documents() if d.name != name)
        if others + tokens > token_budget:
            raise DocumentTooLarge(
                f"{name!r} is about {tokens} tokens; with the {others} already "
                f"uploaded it exceeds the budget of {token_budget}. Remove or "
                "shorten a document, or raise document_token_budget."
            )
        self.db.execute(
            "INSERT INTO documents (name, added_ms, text, est_tokens) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(name) DO UPDATE SET added_ms = excluded.added_ms, "
            "text = excluded.text, est_tokens = excluded.est_tokens",
            (name, now_ms(), text, tokens),
        )
        self.db.commit()
        return next(d for d in self.documents() if d.name == name)

    def remove_document(self, ident: int | str) -> bool:
        column = "id" if isinstance(ident, int) else "name"
        cursor = self.db.execute(f"DELETE FROM documents WHERE {column} = ?", (ident,))
        self.db.commit()
        return cursor.rowcount > 0

    # --- raw utterance log ----------------------------------------------
    def log_utterance(
        self, ts_ms: int, query: str, native_answer: str, route: str, raw: Any = None
    ) -> None:
        self.db.execute(
            "INSERT INTO utterances (ts_ms, query, native_answer, route, raw) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                ts_ms,
                query,
                native_answer,
                route,
                json.dumps(raw or {}, ensure_ascii=False),
            ),
        )
        self.db.commit()

    def recent_utterances(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT id, ts_ms, query, native_answer, route FROM utterances "
            "ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in reversed(rows)]

    def stats(self) -> dict[str, int]:
        count = lambda table, where="": self.db.execute(  # noqa: E731
            f"SELECT COUNT(*) FROM {table} {where}"
        ).fetchone()[0]
        return {
            "sessions": count("sessions"),
            "turns": count("turns"),
            "memories": count("memories", "WHERE active = 1"),
            "documents": count("documents"),
            "utterances": count("utterances"),
        }

    # --- helpers --------------------------------------------------------
    def _write_memory_file(self) -> None:
        if not self.memory_file:
            return
        try:
            self.memory_file.write_text(
                export_memory_markdown(self.memories()), encoding="utf-8"
            )
        except OSError as error:
            log.warning("Could not write %s: %s", self.memory_file, error)

    def _append_transcript(
        self, ts_ms: int, label: str, text: str, tz: tzinfo | None
    ) -> None:
        """Add a line to the day's readable log. The database is the record, so a
        problem with this file must never stop a conversation."""
        if not self.transcript_dir:
            return
        when = datetime.fromtimestamp(ts_ms / 1000, tz)
        try:
            self.transcript_dir.mkdir(parents=True, exist_ok=True)
            path = self.transcript_dir / f"{when:%Y-%m-%d}.md"
            with path.open("a", encoding="utf-8") as f:
                f.write(f"- {when:%H:%M:%S} **{label}**: {text}\n")
        except OSError as error:
            log.warning("Could not write the transcript: %s", error)


def _turn(row: sqlite3.Row) -> Turn:
    return Turn(
        row["id"],
        row["session_id"],
        row["ts_ms"],
        row["role"],
        row["text"],
        json.loads(row["meta"]),
    )


def _session(row: sqlite3.Row) -> Session:
    return Session(
        row["id"],
        row["started_ms"],
        row["last_ms"],
        row["summary"],
        bool(row["consolidated"]),
    )


def export_memory_markdown(memories: Iterable[Memory]) -> str:
    lines = ["# What the assistant remembers", ""]
    lines += [f"- [{m.id}] {m.text}" for m in memories]
    return "\n".join(lines) + "\n"
