"""Session-scoped K/V store for full tool-result bodies.

Why this exists: `tool_result` payloads (read_file dumps, long shell output)
dominate transcript size, and they're re-sent to the model every turn because
`active_messages()` rebuilds context from the on-disk JSONL. Keeping the full
body in context is wasteful once the model has digested the result -- it
rarely needs the full text again, and when it does it can ask.

Design:
* Keyed on `tool_call_id` (globally unique per turn). No secondary indices,
  no hints, no soft delete -- this is a point-lookup store.
* One sqlite file per session, sibling to the transcript JSONL
  (`<session>.tool_results.db`). Scoping matches reality: tool results die
  with the session; memories don't. Keeping them in separate files means a
  future retention sweep on sessions can't accidentally nuke user memories.
* Full body stays in the JSONL too (audit log). This store exists to serve
  the live `recall_tool_result` tool, not to replace the transcript.

The context renderer in `transcript.py::active_messages` truncates tool_result
content to a short prefix plus a suffix telling the model how to recall the
full text. That truncation is the whole point; this store is the recall path.
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path


class ToolResultStore:
    """Thin sqlite wrapper: put(id, ...) / get(id) -> str | None."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # isolation_level=None matches MemoryStore's choice -- explicit
        # transactions, no implicit BEGIN around DDL.
        self._conn = sqlite3.connect(self.path, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tool_results (
                tool_call_id TEXT PRIMARY KEY,
                name         TEXT NOT NULL,
                content      TEXT NOT NULL,
                is_error     INTEGER NOT NULL,
                byte_count   INTEGER NOT NULL,
                created_at   REAL NOT NULL
            )
            """
        )

    def put(
        self, tool_call_id: str, name: str, content: str, is_error: bool
    ) -> None:
        """Store a tool result. Idempotent on tool_call_id (last write wins);
        in practice ids are unique so collisions shouldn't happen, but
        INSERT OR REPLACE keeps the store honest across weird retry paths."""
        self._conn.execute(
            "INSERT OR REPLACE INTO tool_results "
            "(tool_call_id, name, content, is_error, byte_count, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (tool_call_id, name, content, 1 if is_error else 0, len(content), time.time()),
        )

    def get(self, tool_call_id: str) -> str | None:
        cur = self._conn.execute(
            "SELECT content FROM tool_results WHERE tool_call_id = ?",
            (tool_call_id,),
        )
        row = cur.fetchone()
        return row["content"] if row else None


def default_store_path(session_path: Path) -> Path:
    """Sibling db path derived from the session JSONL path.

    `<session>.jsonl` -> `<session>.tool_results.db`. Keeping it next to the
    JSONL means `/fork` can copy the pair as a unit (future work -- fork
    currently only copies the JSONL).
    """
    return session_path.with_suffix(session_path.suffix + ".tool_results.db")
