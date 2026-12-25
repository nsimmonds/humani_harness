"""Session-scoped, queryable snapshots of literal workspace searches."""
from __future__ import annotations

import base64
import json
import sqlite3
import subprocess
import uuid
from contextlib import closing
from pathlib import Path
from threading import Event, Thread, Timer
from typing import Any

from .edit_ops import resolve_in_repo


# Leave space below the transcript's 1 KB tool-result cap for the recall
# pointer suffix (~160 chars including the tool_call_id).
_PAGE_CHARS = 860
_LINE_PREVIEW_CHARS = 300
_MAX_RAW_BYTES = 8 * 1024 * 1024
_MAX_STORED_BYTES = 2 * 1024 * 1024
_MAX_MATCHES = 10_000
_MAX_SEARCHES = 8
_MAX_DB_BYTES = 64 * 1024 * 1024


def _json(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _rg_bytes(value: dict[str, str]) -> bytes:
    if "text" in value:
        return value["text"].encode("utf-8")
    return base64.b64decode(value["bytes"])


def _rg_text(value: dict[str, str]) -> str:
    return _rg_bytes(value).decode("utf-8", errors="replace")


def _capture_search(repo: Path, pattern: str, relative: str, timeout: int) -> tuple[bytes, bool]:
    """Read at most the raw byte budget; kill rg on overflow or timeout.

    Drain stderr separately to avoid deadlocking on a full pipe, retaining
    only a short diagnostic. No raw output is spooled to disk.
    """
    with subprocess.Popen(
        ["rg", "--no-config", "--fixed-strings", "--case-sensitive",
         "--json", "--", pattern, "./" + relative],
        cwd=repo, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as proc:
        assert proc.stdout is not None and proc.stderr is not None
        diagnostic = bytearray()

        def drain_stderr() -> None:
            while chunk := proc.stderr.read(8192):
                diagnostic.extend(chunk[:max(0, 600 - len(diagnostic))])

        def kill() -> None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass

        expired = Event()

        def expire() -> None:
            expired.set()
            kill()

        stderr_reader = Thread(target=drain_stderr, daemon=True)
        timer = Timer(timeout, expire)
        timer.daemon = True
        stderr_reader.start()
        timer.start()
        capped = False
        try:
            raw = proc.stdout.read(_MAX_RAW_BYTES + 1)
            capped = len(raw) > _MAX_RAW_BYTES
            if capped:
                kill()
            proc.wait()
        finally:
            timer.cancel()
            if proc.poll() is None:
                kill()
                proc.wait()
            stderr_reader.join()
        if expired.is_set():
            raise subprocess.TimeoutExpired("rg", timeout)
        if not capped and proc.returncode not in (0, 1):
            raise ValueError(f"ripgrep exited {proc.returncode}: "
                             f"{diagnostic.decode('utf-8', errors='replace')}")
        if capped:
            # Discard the final partial JSON record; all earlier ones are complete.
            raw = raw[:_MAX_RAW_BYTES].rpartition(b"\n")[0]
        return raw, capped


def _line_preview(entry: dict[str, Any], text: str, match_start: int, size: int) -> None:
    if len(text) <= size:
        entry["text"] = text
        return
    start = max(0, min(match_start - size // 3, len(text) - size))
    entry["text"] = text[start:start + size]
    entry["text_start_column"] = start + 1
    entry["text_truncated"] = True


def _relative_path(value: Any) -> Path:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError("path must be a workspace-relative path")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("path must be a workspace-relative path without parent traversal")
    return path


class RepoGrepStore:
    """Persist complete search snapshots; expose only bounded result pages."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        page_size = self._conn.execute("PRAGMA page_size").fetchone()[0]
        self._conn.execute(f"PRAGMA max_page_count = {_MAX_DB_BYTES // page_size}")
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS searches (
                search_id TEXT PRIMARY KEY,
                pattern TEXT NOT NULL,
                path TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                cap_reason TEXT
            );
            CREATE TABLE IF NOT EXISTS matches (
                search_id TEXT NOT NULL REFERENCES searches(search_id),
                ordinal INTEGER NOT NULL,
                path TEXT NOT NULL,
                line INTEGER NOT NULL,
                text TEXT NOT NULL,
                match_start INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (search_id, ordinal)
            );
            CREATE INDEX IF NOT EXISTS matches_by_path
                ON matches (search_id, path, ordinal);
        """)
        # Only needed for sessions created with the original PR implementation.
        for table, column, definition in (
            ("searches", "cap_reason", "TEXT"),
            ("matches", "match_start", "INTEGER NOT NULL DEFAULT 0"),
        ):
            if column not in {row["name"] for row in self._conn.execute(f"PRAGMA table_info({table})")}:
                self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def search(self, repo: Path, pattern: str, path: Path, *, timeout: int) -> str:
        target = resolve_in_repo(str(path), repo)
        if not (target.is_file() or target.is_dir()):
            raise ValueError(f"Not a file or directory: {path}")
        relative = target.relative_to(repo).as_posix()
        search_id = uuid.uuid4().hex[:12]

        raw, capped = _capture_search(repo, pattern, relative, timeout)
        cap_reason = "raw_limit" if capped else None
        with self._conn:
            # Evict old snapshots in the same transaction so a failed search
            # doesn't lose previous results. SQLite reuses their freed pages.
            stale = self._conn.execute(
                "SELECT search_id FROM searches ORDER BY rowid DESC LIMIT -1 OFFSET ?",
                (_MAX_SEARCHES - 1,),
            ).fetchall()
            self._conn.executemany("DELETE FROM matches WHERE search_id = ?", stale)
            self._conn.executemany("DELETE FROM searches WHERE search_id = ?", stale)
            self._conn.execute(
                "INSERT INTO searches (search_id, pattern, path) VALUES (?, ?, ?)",
                (search_id, pattern, relative),
            )
            ordinal = stored_bytes = 0
            for line in raw.split(b"\n"):
                if not line:
                    continue
                event = json.loads(line)
                if event["type"] != "match":
                    continue
                data = event["data"]
                match_path = Path(_rg_text(data["path"])).as_posix()
                line_bytes = _rg_bytes(data["lines"])
                text = line_bytes.decode("utf-8", errors="replace").rstrip("\r\n")
                # Charge both stored strings plus a fixed allowance for row metadata.
                size = len(match_path.encode("utf-8")) + len(text.encode("utf-8")) + 64
                if ordinal >= _MAX_MATCHES or stored_bytes + size > _MAX_STORED_BYTES:
                    cap_reason = "match_limit" if ordinal >= _MAX_MATCHES else "storage_limit"
                    break
                submatches = data.get("submatches") or []
                byte_start = submatches[0]["start"] if submatches else 0
                match_start = len(line_bytes[:byte_start].decode("utf-8", errors="replace"))
                self._conn.execute(
                    "INSERT INTO matches (search_id, ordinal, path, line, text, match_start) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (search_id, ordinal, match_path, data["line_number"], text, match_start),
                )
                stored_bytes += size
                ordinal += 1
            self._conn.execute("UPDATE searches SET cap_reason = ? WHERE search_id = ?",
                               (cap_reason, search_id))

        total, file_count = self._conn.execute(
            "SELECT COUNT(*), COUNT(DISTINCT path) FROM matches WHERE search_id = ?",
            (search_id,),
        ).fetchone()
        result = {"search_id": search_id, "complete": cap_reason is None,
                  "cap_reason": cap_reason, "match_count": total,
                  "file_count": file_count, "files": [], "files_truncated": False}
        files = self._conn.execute(
            "SELECT path, COUNT(*) AS match_count FROM matches WHERE search_id = ? "
            "GROUP BY path ORDER BY match_count DESC, path LIMIT 12", (search_id,),
        )
        for row in files:
            result["files"].append(dict(row))
            if len(_json(result)) > _PAGE_CHARS:
                result["files"].pop()
                break
        result["files_truncated"] = len(result["files"]) < file_count
        return _json(result)

    def page(self, search_id: str, *, path: str | None, offset: int, limit: int) -> str:
        search = self._conn.execute(
            "SELECT cap_reason FROM searches WHERE search_id = ?", (search_id,),
        ).fetchone()
        if search is None:
            raise ValueError(f"Unknown or expired search ID: {search_id}; rerun repo_grep")
        where = "search_id = ?"
        params: list[Any] = [search_id]
        if path is not None:
            where += " AND path = ?"
            params.append(path)
        total = self._conn.execute(
            f"SELECT COUNT(*) FROM matches WHERE {where}", params,
        ).fetchone()[0]
        result = {"search_id": search_id, "complete": search["cap_reason"] is None,
                  "cap_reason": search["cap_reason"], "match_count": total,
                  "results": [], "next_offset": None}
        rows = self._conn.execute(
            f"SELECT path, line, text, match_start, ordinal FROM matches WHERE {where} "
            "ORDER BY ordinal LIMIT ? OFFSET ?", [*params, limit, offset],
        )
        for row in rows:
            entry = {"path": row["path"], "line": row["line"]}
            size = _LINE_PREVIEW_CHARS
            _line_preview(entry, row["text"], row["match_start"], size)
            result["results"].append(entry)
            end = offset + len(result["results"])
            result["next_offset"] = end if end < total else None
            if len(_json(result)) > _PAGE_CHARS:
                if len(result["results"]) > 1:
                    result["results"].pop()
                    result["next_offset"] = end - 1
                    break
                # Fit an oversized first row, including JSON escaping and
                # next_offset; retain the full row in SQLite. Always advance.
                while size and len(_json(result)) > _PAGE_CHARS:
                    size //= 2
                    _line_preview(entry, row["text"], row["match_start"], size)
                while entry["path"] and len(_json(result)) > _PAGE_CHARS:
                    entry["path"] = entry["path"][:len(entry["path"]) // 2]
                    entry["path_truncated"] = True
                    entry["match_ordinal"] = row["ordinal"]
        rendered = _json(result)
        if len(rendered) > _PAGE_CHARS:
            raise ValueError("result metadata exceeds page budget")
        return rendered


def dispatch_repo_grep(
    name: str, arguments: dict[str, Any], *, root: Path,
    session_path: Path, timeout: int,
) -> tuple[str, bool]:
    """Validate both native tool schemas and open a short-lived SQLite handle.

    Deriving the database from the transcript preserves results across reload,
    model swaps and resume without wiring a live connection through ReplState.
    """
    try:
        if name == "repo_grep":
            if arguments.keys() - {"pattern", "path"}:
                raise ValueError("Unsupported arguments")
            pattern = arguments.get("pattern")
            if (not isinstance(pattern, str) or not pattern or "\x00" in pattern
                    or pattern.splitlines() != [pattern]):
                raise ValueError("pattern must be a non-empty single-line literal string")
            path = _relative_path(arguments.get("path", "."))
            with closing(RepoGrepStore(session_path.with_suffix(session_path.suffix + ".grep.db"))) as store:
                return store.search(root, pattern, path, timeout=timeout), False
        if arguments.keys() - {"search_id", "path", "offset", "limit"}:
            raise ValueError("Unsupported arguments")
        search_id = arguments.get("search_id")
        if not isinstance(search_id, str) or not search_id:
            raise ValueError("search_id is required")
        raw_path = arguments.get("path")
        path = _relative_path(raw_path).as_posix() if raw_path is not None else None
        offset = arguments.get("offset", 0)
        limit = arguments.get("limit", 20)
        if type(offset) is not int or not 0 <= offset < 2**63:
            raise ValueError("offset must be a non-negative integer")
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("limit must be an integer from 1 to 100")
        with closing(RepoGrepStore(session_path.with_suffix(session_path.suffix + ".grep.db"))) as store:
            return store.page(search_id, path=path, offset=offset, limit=limit), False
    except FileNotFoundError:
        return f"{name}: ripgrep (rg) is required; install it and put it on PATH.", True
    except subprocess.TimeoutExpired:
        return f"{name}: search timed out; narrow the search.", True
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        return f"{name}: {exc}", True
