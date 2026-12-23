"""SQLite-backed user memory store.

Memories are atomic facts the model has persisted across sessions. Each
memory has a body (the full text) and zero or more hints (short pointer
labels used for retrieval). The model emits bodies; hints are the menu
it scans when deciding whether to `recall()` a memory into fresh context.

Lifecycle, in prose because it matters:
  * `~/.humani/memory.db` (or `$HUMANI_MEMORY_PATH`) is the single source
    of truth. No in-memory shadow state owned by callers -- the store
    owns caching.
  * Soft delete only: `deleted_at IS NOT NULL` rows are invisible to
    every read path. Hard delete is never wired because `/memory undelete`
    is cheap to add and silent data loss isn't.
  * Hints are a separate table so a query like "any live memory with
    hint X" is an index lookup, not a scan.

Nothing here knows about the harness loop, adapters, or the transcript --
that wiring lives in core_loop and app.py. This module is just the store.
"""
from __future__ import annotations

import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


DEFAULT_PATH = Path.home() / ".humani" / "memory.db"

# Size caps protect baseline token usage: every memory_load event reloads
# every live body into context, so a model that remembers a whole file
# would permanently inflate the prompt. These are per-row and aggregate
# gates in the store itself -- tool-side rejections surface a clean error
# to the model.
MAX_BODY_CHARS = 1024
MAX_TOTAL_LIVE_CHARS = 50_000


@dataclass(frozen=True)
class Memory:
    id: int
    body: str
    hints: tuple[str, ...]
    created_at: float
    source_event_id: str | None
    source_provider: str | None
    source_model: str | None
    last_used_at: float | None
    use_count: int


def _resolve_path(path: Path | None) -> Path:
    if path is not None:
        return path
    env = os.environ.get("HUMANI_MEMORY_PATH")
    return Path(env).expanduser() if env else DEFAULT_PATH


class MemoryStore:
    """Thin SQLite wrapper. One file per user; safe to reopen repeatedly."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = _resolve_path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # `isolation_level=None` gives us explicit transactions via BEGIN;
        # the default implicit mode interacts poorly with DDL + bulk inserts.
        self._conn = sqlite3.connect(self.path, isolation_level=None)
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    # ---- schema --------------------------------------------------------

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                body            TEXT NOT NULL,
                created_at      REAL NOT NULL,
                source_event_id TEXT,
                source_provider TEXT,
                source_model    TEXT,
                last_used_at    REAL,
                use_count       INTEGER NOT NULL DEFAULT 0,
                deleted_at      REAL
            );
            CREATE TABLE IF NOT EXISTS memory_hints (
                memory_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
                hint      TEXT NOT NULL,
                PRIMARY KEY (memory_id, hint)
            );
            CREATE INDEX IF NOT EXISTS idx_memory_hints_hint ON memory_hints(hint);
            CREATE INDEX IF NOT EXISTS idx_memories_deleted  ON memories(deleted_at);
            """
        )

    # ---- internal: the soft-delete gate --------------------------------

    _LIVE_PREDICATE = "m.deleted_at IS NULL"

    # ---- writes --------------------------------------------------------

    def remember(
        self,
        body: str,
        hints: Iterable[str] = (),
        *,
        source_event_id: str | None = None,
        source_provider: str | None = None,
        source_model: str | None = None,
        now: float | None = None,
    ) -> Memory:
        """Insert a new memory. Hints are normalized (stripped, lowercased,
        deduplicated); empty strings dropped. Body is stored verbatim up to
        MAX_BODY_CHARS; aggregate live bodies capped at MAX_TOTAL_LIVE_CHARS."""
        if not isinstance(body, str) or not body.strip():
            raise ValueError("memory body must be non-empty string")
        stripped_body = body.strip()
        if len(stripped_body) > MAX_BODY_CHARS:
            raise ValueError(
                f"memory body is {len(stripped_body)} chars; cap is "
                f"{MAX_BODY_CHARS}. Shorten or split into multiple memories."
            )
        current_total = self._total_live_body_chars()
        if current_total + len(stripped_body) > MAX_TOTAL_LIVE_CHARS:
            raise ValueError(
                f"saving would exceed the aggregate live-memory cap "
                f"({MAX_TOTAL_LIVE_CHARS} chars; currently {current_total}). "
                "Delete or edit older memories first."
            )
        ts = now if now is not None else time.time()
        norm_hints = _normalize_hints(hints)
        cur = self._conn.cursor()
        cur.execute("BEGIN")
        try:
            cur.execute(
                "INSERT INTO memories (body, created_at, source_event_id, "
                "source_provider, source_model) VALUES (?, ?, ?, ?, ?)",
                (stripped_body, ts, source_event_id, source_provider, source_model),
            )
            mem_id = cur.lastrowid
            if mem_id is None:
                raise RuntimeError("sqlite did not return a rowid")
            for h in norm_hints:
                cur.execute(
                    "INSERT OR IGNORE INTO memory_hints (memory_id, hint) VALUES (?, ?)",
                    (mem_id, h),
                )
            cur.execute("COMMIT")
        except Exception:
            cur.execute("ROLLBACK")
            raise
        return self.get(mem_id)  # type: ignore[return-value]

    def delete(self, memory_id: int, *, now: float | None = None) -> bool:
        """Soft delete. Returns True if a live row was marked deleted."""
        ts = now if now is not None else time.time()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE memories SET deleted_at = ? WHERE id = ? AND deleted_at IS NULL",
            (ts, memory_id),
        )
        return cur.rowcount > 0

    def undelete(self, memory_id: int) -> bool:
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE memories SET deleted_at = NULL WHERE id = ? AND deleted_at IS NOT NULL",
            (memory_id,),
        )
        return cur.rowcount > 0

    def edit(
        self,
        memory_id: int,
        *,
        body: str | None = None,
        hints: Iterable[str] | None = None,
    ) -> Memory | None:
        """Edit body and/or replace the hint set. Returns the updated Memory,
        or None if the id doesn't exist or is soft-deleted."""
        if self.get(memory_id) is None:
            return None
        cur = self._conn.cursor()
        cur.execute("BEGIN")
        try:
            if body is not None:
                stripped = body.strip()
                if not stripped:
                    raise ValueError("memory body must be non-empty")
                if len(stripped) > MAX_BODY_CHARS:
                    raise ValueError(
                        f"memory body is {len(stripped)} chars; cap is "
                        f"{MAX_BODY_CHARS}."
                    )
                # Aggregate cap also applies on edit: compute the total
                # as it would be *after* this update (drop the old body's
                # size, add the new body's size).
                current = self.get(memory_id)
                delta = len(stripped) - (len(current.body) if current else 0)
                if self._total_live_body_chars() + delta > MAX_TOTAL_LIVE_CHARS:
                    raise ValueError(
                        f"edit would exceed the aggregate live-memory cap "
                        f"({MAX_TOTAL_LIVE_CHARS} chars)."
                    )
                cur.execute(
                    "UPDATE memories SET body = ? WHERE id = ?",
                    (stripped, memory_id),
                )
            if hints is not None:
                cur.execute(
                    "DELETE FROM memory_hints WHERE memory_id = ?", (memory_id,)
                )
                for h in _normalize_hints(hints):
                    cur.execute(
                        "INSERT OR IGNORE INTO memory_hints (memory_id, hint) "
                        "VALUES (?, ?)",
                        (memory_id, h),
                    )
            cur.execute("COMMIT")
        except Exception:
            cur.execute("ROLLBACK")
            raise
        return self.get(memory_id)

    # ---- reads ---------------------------------------------------------
    #
    # Every read path funnels through _rows_to_memories, which only
    # consumes rows that passed `_LIVE_PREDICATE`. There is no public
    # method that returns deleted memories by default -- callers that
    # want tombstones must call `list_including_deleted` explicitly.

    def get(self, memory_id: int) -> Memory | None:
        cur = self._conn.cursor()
        cur.execute(
            f"SELECT m.* FROM memories m "
            f"WHERE m.id = ? AND {self._LIVE_PREDICATE}",
            (memory_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._rows_to_memories([row])[0]

    def all(self) -> list[Memory]:
        """Every live memory, newest first. Used for startup/compaction load."""
        cur = self._conn.cursor()
        cur.execute(
            f"SELECT m.* FROM memories m WHERE {self._LIVE_PREDICATE} "
            f"ORDER BY m.id ASC"
        )
        return self._rows_to_memories(cur.fetchall())

    def recall(
        self,
        hints: Iterable[str],
        *,
        now: float | None = None,
        bump_usage: bool = True,
    ) -> list[Memory]:
        """Return live memories with at least one matching hint. Bumps
        last_used_at and use_count on the returned set unless `bump_usage`
        is False (tests, or read-only inspection)."""
        wanted = _normalize_hints(hints)
        if not wanted:
            return []
        placeholders = ",".join("?" * len(wanted))
        cur = self._conn.cursor()
        cur.execute(
            f"SELECT DISTINCT m.* FROM memories m "
            f"JOIN memory_hints h ON h.memory_id = m.id "
            f"WHERE h.hint IN ({placeholders}) AND {self._LIVE_PREDICATE} "
            f"ORDER BY m.id ASC",
            wanted,
        )
        rows = cur.fetchall()
        mems = self._rows_to_memories(rows)
        if bump_usage and mems:
            ts = now if now is not None else time.time()
            ids = [m.id for m in mems]
            qmarks = ",".join("?" * len(ids))
            cur.execute(
                f"UPDATE memories SET last_used_at = ?, use_count = use_count + 1 "
                f"WHERE id IN ({qmarks})",
                [ts, *ids],
            )
        return mems

    def all_hints(self) -> list[str]:
        """Distinct hints across every live memory, alphabetized. This is
        the 'tag menu' that lives in the system prompt."""
        cur = self._conn.cursor()
        cur.execute(
            f"SELECT DISTINCT h.hint FROM memory_hints h "
            f"JOIN memories m ON m.id = h.memory_id "
            f"WHERE {self._LIVE_PREDICATE} "
            f"ORDER BY h.hint ASC"
        )
        return [r["hint"] for r in cur.fetchall()]

    def _total_live_body_chars(self) -> int:
        cur = self._conn.cursor()
        cur.execute(
            f"SELECT COALESCE(SUM(LENGTH(body)), 0) AS total FROM memories m "
            f"WHERE {self._LIVE_PREDICATE}"
        )
        return int(cur.fetchone()["total"])

    def list_including_deleted(self) -> list[Memory]:
        """Escape hatch for `/memory` admin commands. Never used by the
        prompt-build or recall paths. Returns tombstones too."""
        cur = self._conn.cursor()
        cur.execute("SELECT m.* FROM memories m ORDER BY m.id ASC")
        return self._rows_to_memories(cur.fetchall(), include_deleted=True)

    # ---- row assembly --------------------------------------------------

    def _rows_to_memories(
        self, rows: list[sqlite3.Row], *, include_deleted: bool = False
    ) -> list[Memory]:
        if not rows:
            return []
        ids = [r["id"] for r in rows]
        qmarks = ",".join("?" * len(ids))
        cur = self._conn.cursor()
        cur.execute(
            f"SELECT memory_id, hint FROM memory_hints "
            f"WHERE memory_id IN ({qmarks}) ORDER BY hint ASC",
            ids,
        )
        hints_by_id: dict[int, list[str]] = {}
        for h in cur.fetchall():
            hints_by_id.setdefault(h["memory_id"], []).append(h["hint"])
        out: list[Memory] = []
        for r in rows:
            if not include_deleted and r["deleted_at"] is not None:
                # Defensive: callers shouldn't reach here with a deleted row,
                # but filter anyway so a future refactor can't bypass the gate.
                continue
            out.append(
                Memory(
                    id=r["id"],
                    body=r["body"],
                    hints=tuple(hints_by_id.get(r["id"], [])),
                    created_at=r["created_at"],
                    source_event_id=r["source_event_id"],
                    source_provider=r["source_provider"],
                    source_model=r["source_model"],
                    last_used_at=r["last_used_at"],
                    use_count=r["use_count"],
                )
            )
        return out


def _normalize_hints(hints: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for h in hints or ():
        if not isinstance(h, str):
            continue
        s = h.strip().lower()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out
