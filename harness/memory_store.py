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
import secrets
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


DEFAULT_PATH = Path.home() / ".humani" / "memory.db"

# Hash-ID length. 7 hex chars = 28 bits = 268M-entry space. At 10k live
# memories the birthday-collision probability is ~0.02%, and the INSERT
# path retries on the (vanishingly rare) PRIMARY KEY collision anyway.
# Short enough to stay human-readable in logs; long enough to be a safe
# globally-unique handle across any number of stores (user + repo + any
# future scope we add). Change only via migration.
_HASH_ID_BYTES = 4  # token_hex yields 2*bytes chars; we slice to 7
_HASH_ID_LEN = 7
_ID_COLLISION_RETRIES = 8

# Size caps protect baseline token usage: every memory_load event reloads
# every live body into context, so a model that remembers a whole file
# would permanently inflate the prompt. These are per-row and aggregate
# gates in the store itself -- tool-side rejections surface a clean error
# to the model.
MAX_BODY_CHARS = 1024
MAX_TOTAL_LIVE_CHARS = 50_000


@dataclass(frozen=True)
class Memory:
    id: str
    body: str
    hints: tuple[str, ...]
    created_at: float
    source_event_id: str | None
    source_provider: str | None
    source_model: str | None
    last_used_at: float | None
    use_count: int
    # Which store this memory lives in. Stamped by the owning MemoryStore
    # instance. "user" for the global ~/.humani db; "repo" for the
    # per-workspace .humani db. LayeredMemoryStore uses this to render
    # prefixed ids (`#r5`, `#u5`) so the model can distinguish them in
    # memory_load events and save confirmations.
    scope: str = "user"


def _resolve_path(path: Path | None) -> Path:
    if path is not None:
        return path
    env = os.environ.get("HUMANI_MEMORY_PATH")
    return Path(env).expanduser() if env else DEFAULT_PATH


class MemoryStore:
    """Thin SQLite wrapper. One file per user; safe to reopen repeatedly."""

    def __init__(self, path: Path | None = None, *, scope_label: str = "user") -> None:
        self.path = _resolve_path(path)
        # Stamped on every Memory this store returns, so LayeredMemoryStore
        # can tell repo-scope rows apart from user-scope rows after the
        # union. Not persisted in sqlite -- the db itself IS the scope.
        self.scope_label = scope_label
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
        """Create the current-schema tables if missing, and migrate in
        place from the pre-hash-id INTEGER schema if we detect it.

        Migration is a one-shot: on first open of an old db we dump every
        row (live + tombstoned) in Python, drop the tables, recreate at
        the new schema, and reinsert with freshly-generated hash ids,
        remapping old int ids to new hash ids for the hints join. Done
        inside a single transaction; a crash mid-migration leaves the
        old schema intact.
        """
        cur = self._conn.cursor()
        # Detect legacy INTEGER-id schema. `memories` may not exist yet
        # (fresh db); in that case we fall straight through to CREATE.
        cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='memories'"
        )
        if cur.fetchone() is not None:
            cur.execute("PRAGMA table_info(memories)")
            id_col = next(
                (r for r in cur.fetchall() if r["name"] == "id"), None
            )
            if id_col is not None and id_col["type"].upper() == "INTEGER":
                self._migrate_int_ids_to_hash()
                # Fall through to CREATE IF NOT EXISTS, which is a no-op
                # now that migration recreated the tables at the new shape.

        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id              TEXT PRIMARY KEY,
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
                memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
                hint      TEXT NOT NULL,
                PRIMARY KEY (memory_id, hint)
            );
            CREATE INDEX IF NOT EXISTS idx_memory_hints_hint ON memory_hints(hint);
            CREATE INDEX IF NOT EXISTS idx_memories_deleted  ON memories(deleted_at);
            """
        )

    def _migrate_int_ids_to_hash(self) -> None:
        """Rewrite the memories + memory_hints tables from INTEGER ids to
        hash TEXT ids. Preserves every column and every row, including
        soft-deleted ones. Runs inside a single transaction so a crash
        here rolls back to the old schema cleanly.
        """
        cur = self._conn.cursor()
        cur.execute("BEGIN")
        try:
            # Dump everything first (Python-side) so we have the whole
            # dataset in hand before we touch the schema.
            cur.execute(
                "SELECT id, body, created_at, source_event_id, "
                "source_provider, source_model, last_used_at, use_count, "
                "deleted_at FROM memories ORDER BY id ASC"
            )
            old_rows = [dict(r) for r in cur.fetchall()]
            cur.execute("SELECT memory_id, hint FROM memory_hints")
            old_hints = [dict(r) for r in cur.fetchall()]

            # Generate new hash ids, keeping a map old_int -> new_hash.
            # Collisions inside the migration batch are detected against
            # `used` (in-memory) before we insert.
            used: set[str] = set()
            id_map: dict[int, str] = {}
            for r in old_rows:
                new_id = _generate_unique_hash_id(used)
                used.add(new_id)
                id_map[int(r["id"])] = new_id

            # NOTE: sqlite3's `executescript` implicitly COMMITs any open
            # transaction before running, which would blow away our BEGIN
            # and leave the migration non-atomic. Issue each DDL as a
            # separate execute() so the whole thing stays inside one txn.
            cur.execute("DROP TABLE IF EXISTS memory_hints")
            cur.execute("DROP TABLE IF EXISTS memories")
            cur.execute(
                "CREATE TABLE memories ("
                "id TEXT PRIMARY KEY, "
                "body TEXT NOT NULL, "
                "created_at REAL NOT NULL, "
                "source_event_id TEXT, "
                "source_provider TEXT, "
                "source_model TEXT, "
                "last_used_at REAL, "
                "use_count INTEGER NOT NULL DEFAULT 0, "
                "deleted_at REAL"
                ")"
            )
            cur.execute(
                "CREATE TABLE memory_hints ("
                "memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE, "
                "hint TEXT NOT NULL, "
                "PRIMARY KEY (memory_id, hint)"
                ")"
            )
            cur.execute(
                "CREATE INDEX idx_memory_hints_hint ON memory_hints(hint)"
            )
            cur.execute(
                "CREATE INDEX idx_memories_deleted ON memories(deleted_at)"
            )

            for r in old_rows:
                cur.execute(
                    "INSERT INTO memories (id, body, created_at, "
                    "source_event_id, source_provider, source_model, "
                    "last_used_at, use_count, deleted_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        id_map[int(r["id"])],
                        r["body"],
                        r["created_at"],
                        r["source_event_id"],
                        r["source_provider"],
                        r["source_model"],
                        r["last_used_at"],
                        r["use_count"],
                        r["deleted_at"],
                    ),
                )
            for h in old_hints:
                old_int = int(h["memory_id"])
                if old_int not in id_map:
                    # Dangling hint (shouldn't happen under the FK, but
                    # be defensive). Drop silently -- it would fail the
                    # new FK anyway.
                    continue
                cur.execute(
                    "INSERT OR IGNORE INTO memory_hints (memory_id, hint) "
                    "VALUES (?, ?)",
                    (id_map[old_int], h["hint"]),
                )
            cur.execute("COMMIT")
        except Exception:
            cur.execute("ROLLBACK")
            raise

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
            # Generate a hash id, retry on the (vanishingly rare) PK
            # collision. 28 bits of space + <10k live rows means we expect
            # zero collisions in practice; the retry loop exists to keep
            # that guarantee honest at any db size.
            mem_id: str | None = None
            for _ in range(_ID_COLLISION_RETRIES):
                candidate = _generate_hash_id()
                try:
                    cur.execute(
                        "INSERT INTO memories (id, body, created_at, "
                        "source_event_id, source_provider, source_model) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (candidate, stripped_body, ts, source_event_id,
                         source_provider, source_model),
                    )
                except sqlite3.IntegrityError:
                    continue
                mem_id = candidate
                break
            if mem_id is None:
                raise RuntimeError(
                    f"could not generate a unique memory id after "
                    f"{_ID_COLLISION_RETRIES} attempts"
                )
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

    def delete(self, memory_id: str, *, now: float | None = None) -> bool:
        """Soft delete. Returns True if a live row was marked deleted."""
        ts = now if now is not None else time.time()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE memories SET deleted_at = ? WHERE id = ? AND deleted_at IS NULL",
            (ts, memory_id),
        )
        return cur.rowcount > 0

    def undelete(self, memory_id: str) -> bool:
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE memories SET deleted_at = NULL WHERE id = ? AND deleted_at IS NOT NULL",
            (memory_id,),
        )
        return cur.rowcount > 0

    def edit(
        self,
        memory_id: str,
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

    def get(self, memory_id: str) -> Memory | None:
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
        """Every live memory, oldest first. Used for startup/compaction load.

        Order is `created_at` now that ids are random hashes -- the old
        `ORDER BY id` worked by accident when ids were autoincrement ints.
        `id ASC` is a stable tiebreaker for rows written in the same tick."""
        cur = self._conn.cursor()
        cur.execute(
            f"SELECT m.* FROM memories m WHERE {self._LIVE_PREDICATE} "
            f"ORDER BY m.created_at ASC, m.id ASC"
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
            f"ORDER BY m.created_at ASC, m.id ASC",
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
        cur.execute(
            "SELECT m.* FROM memories m ORDER BY m.created_at ASC, m.id ASC"
        )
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
        hints_by_id: dict[str, list[str]] = {}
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
                    scope=self.scope_label,
                )
            )
        return out


def _generate_hash_id() -> str:
    """7-char lowercase hex id. `secrets.token_hex(4)` gives us 8 chars
    of cryptographic randomness; we slice to 7 to match _HASH_ID_LEN.
    Collision handling is the caller's problem (retry at insert time, or
    pre-check against a known set during migration)."""
    return secrets.token_hex(_HASH_ID_BYTES)[:_HASH_ID_LEN]


def _generate_unique_hash_id(used: set[str]) -> str:
    """In-memory collision-avoiding variant for batch migrations, where
    the destination table doesn't yet have the rows and we can't rely on
    a UNIQUE constraint to catch dupes. Raises if we can't find a free
    id after _ID_COLLISION_RETRIES tries (astronomically unlikely)."""
    for _ in range(_ID_COLLISION_RETRIES):
        candidate = _generate_hash_id()
        if candidate not in used:
            return candidate
    raise RuntimeError(
        f"could not generate a unique memory id after "
        f"{_ID_COLLISION_RETRIES} attempts"
    )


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


# ---- Layered (hierarchical / contextual) store ----------------------------
#
# Two MemoryStore instances composed as one:
#   * user: ~/.humani/memory.db (always present)
#   * repo: <workspace>/.humani/memory.db (present only when the workspace
#     has opted in by creating a `.humani/` directory)
#
# Read semantics: every public read method returns the union of both stores.
# For `all()` and memory_load rendering, repo memories come first so they
# show up above the user-scope ones in the model's context -- "closer to
# the work" = "higher priority to notice".
#
# Write semantics: `remember(scope=...)` routes the write.
#   * scope == "repo"  -> repo store (error if no repo store)
#   * scope == "user"  -> user store
#   * scope is None    -> repo if a repo store exists, else user
# This matches "repo if exists unless user instructs otherwise".
#
# The layered store does not advertise edit / delete / get by id -- those
# would need to disambiguate repo-vs-user at the API boundary. A future
# `forget(id)` tool can look the id up in both stores (they're globally
# unique) and dispatch to the right scope on the hit.


def format_memory_id(mem: Memory) -> str:
    """Display form of a memory id. Hash ids are globally unique across
    every store, so the raw id is enough -- no scope prefix needed. Kept
    as a function (rather than inlined) so a future display tweak lives
    in one place."""
    return mem.id


class LayeredMemoryStore:
    """Compose a user-scope store with an optional repo-scope store.

    Mirrors the subset of MemoryStore that HarnessLoop uses:
    `all()`, `all_hints()`, `recall()`, `remember()`. Enough shape overlap
    that HarnessLoop doesn't need to know whether it has a layered store
    or a plain MemoryStore -- except when it wants scope-aware display,
    which is the whole point.
    """

    def __init__(
        self,
        user: MemoryStore,
        repo: MemoryStore | None = None,
    ) -> None:
        if user.scope_label != "user":
            raise ValueError(
                f"user store must have scope_label='user', got {user.scope_label!r}"
            )
        if repo is not None and repo.scope_label != "repo":
            raise ValueError(
                f"repo store must have scope_label='repo', got {repo.scope_label!r}"
            )
        self.user = user
        self.repo = repo

    # ---- reads --------------------------------------------------------

    def all(self) -> list[Memory]:
        """Repo-first, then user. Order is observable: the model sees repo
        memories above user memories in the memory_load event. Rationale:
        a project-specific fact ("this repo uses X convention") usually
        beats a global fact if the hints collide."""
        out: list[Memory] = []
        if self.repo is not None:
            out.extend(self.repo.all())
        out.extend(self.user.all())
        return out

    def all_hints(self) -> list[str]:
        """Union across both scopes, alphabetized. Deliberately unqualified
        -- the hint menu is a cheap retrieval tag, not a scope guide. If
        the same hint lives in both scopes, the user sees it once."""
        seen: set[str] = set()
        for s in (self.repo, self.user):
            if s is None:
                continue
            for h in s.all_hints():
                seen.add(h)
        return sorted(seen)

    def recall(
        self,
        hints: Iterable[str],
        *,
        now: float | None = None,
        bump_usage: bool = True,
    ) -> list[Memory]:
        """Recall from both stores. Repo results first (same ordering
        rationale as `all()`)."""
        out: list[Memory] = []
        if self.repo is not None:
            out.extend(self.repo.recall(hints, now=now, bump_usage=bump_usage))
        out.extend(self.user.recall(hints, now=now, bump_usage=bump_usage))
        return out

    # ---- writes -------------------------------------------------------

    def remember(
        self,
        body: str,
        hints: Iterable[str] = (),
        *,
        scope: str | None = None,
        source_event_id: str | None = None,
        source_provider: str | None = None,
        source_model: str | None = None,
        now: float | None = None,
    ) -> Memory:
        """Route a write by scope.

        * `scope="repo"` -- write to the repo store; raise if absent.
        * `scope="user"` -- write to the user store.
        * `scope is None` -- repo if available, else user.
        """
        target = self._resolve_write_scope(scope)
        return target.remember(
            body,
            hints,
            source_event_id=source_event_id,
            source_provider=source_provider,
            source_model=source_model,
            now=now,
        )

    def _resolve_write_scope(self, scope: str | None) -> MemoryStore:
        if scope is None:
            return self.repo if self.repo is not None else self.user
        if scope == "repo":
            if self.repo is None:
                raise ValueError(
                    "repo scope requested but no repo memory db is "
                    "initialized for this workspace (create `.humani/` "
                    "to enable)"
                )
            return self.repo
        if scope == "user":
            return self.user
        raise ValueError(
            f"unknown memory scope {scope!r}; expected 'repo' or 'user'"
        )
