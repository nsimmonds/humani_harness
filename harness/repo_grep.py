"""Session-scoped, queryable snapshots of literal workspace searches."""
from __future__ import annotations

import base64
import json
import sqlite3
import subprocess
import tempfile
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any

from .edit_ops import resolve_in_repo


# Leave space below the transcript's 2 Ki-character tool-result preview.
_PAGE_CHARS = 1800
_LINE_PREVIEW_CHARS = 300


def _json(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _rg_text(value: dict[str, str]) -> str:
    if "text" in value:
        return value["text"]
    return base64.b64decode(value["bytes"]).decode("utf-8", errors="replace")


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
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS searches (
                search_id TEXT PRIMARY KEY,
                pattern TEXT NOT NULL,
                path TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS matches (
                search_id TEXT NOT NULL REFERENCES searches(search_id),
                ordinal INTEGER NOT NULL,
                path TEXT NOT NULL,
                line INTEGER NOT NULL,
                text TEXT NOT NULL,
                PRIMARY KEY (search_id, ordinal)
            );
            CREATE INDEX IF NOT EXISTS matches_by_path
                ON matches (search_id, path, ordinal);
        """)

    def close(self) -> None:
        self._conn.close()

    def search(self, repo: Path, pattern: str, path: Path, *, timeout: int) -> str:
        target = resolve_in_repo(str(path), repo)
        if not (target.is_file() or target.is_dir()):
            raise ValueError(f"Not a file or directory: {path}")
        relative = target.relative_to(repo).as_posix()
        search_id = uuid.uuid4().hex[:12]

        # Spool raw rg JSON rather than retaining a large buffer in RAM or
        # passing through CommandRunner's intentionally truncated stdout.
        with tempfile.TemporaryFile() as output:
            proc = subprocess.run(
                ["rg", "--no-config", "--fixed-strings", "--case-sensitive",
                 "--json", "--", pattern, "./" + relative],
                cwd=repo, stdin=subprocess.DEVNULL, stdout=output,
                stderr=subprocess.PIPE, timeout=timeout,
            )
            if proc.returncode not in (0, 1):
                detail = proc.stderr.decode("utf-8", errors="replace")[:600]
                raise ValueError(f"ripgrep exited {proc.returncode}: {detail}")
            output.seek(0)
            with self._conn:
                self._conn.execute(
                    "INSERT INTO searches (search_id, pattern, path) VALUES (?, ?, ?)",
                    (search_id, pattern, relative),
                )
                ordinal = 0
                for raw in output:
                    event = json.loads(raw)
                    if event["type"] != "match":
                        continue
                    data = event["data"]
                    match_path = Path(_rg_text(data["path"])).as_posix()
                    self._conn.execute(
                        "INSERT INTO matches VALUES (?, ?, ?, ?, ?)",
                        (search_id, ordinal, match_path, data["line_number"],
                         _rg_text(data["lines"]).rstrip("\r\n")),
                    )
                    ordinal += 1

        total, file_count = self._conn.execute(
            "SELECT COUNT(*), COUNT(DISTINCT path) FROM matches WHERE search_id = ?",
            (search_id,),
        ).fetchone()
        result = {"search_id": search_id, "match_count": total,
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
        if not self._conn.execute(
            "SELECT 1 FROM searches WHERE search_id = ?", (search_id,),
        ).fetchone():
            raise ValueError(f"Unknown search ID: {search_id}")
        where = "search_id = ?"
        params: list[Any] = [search_id]
        if path is not None:
            where += " AND path = ?"
            params.append(path)
        total = self._conn.execute(
            f"SELECT COUNT(*) FROM matches WHERE {where}", params,
        ).fetchone()[0]
        result = {"search_id": search_id, "match_count": total,
                  "results": [], "next_offset": None}
        rows = self._conn.execute(
            f"SELECT path, line, text FROM matches WHERE {where} "
            "ORDER BY ordinal LIMIT ? OFFSET ?", [*params, limit, offset],
        )
        for row in rows:
            entry = dict(row)
            if len(entry["text"]) > _LINE_PREVIEW_CHARS:
                entry["text"] = entry["text"][:_LINE_PREVIEW_CHARS]
                entry["text_truncated"] = True
            result["results"].append(entry)
            if len(_json(result)) > _PAGE_CHARS:
                if len(result["results"]) > 1:
                    result["results"].pop()
                    break
                # JSON escaping can expand even a short line considerably.
                # Shrink only its preview, never the stored line or path.
                while entry["text"] and len(_json(result)) > _PAGE_CHARS:
                    entry["text"] = entry["text"][:len(entry["text"]) // 2]
                    entry["text_truncated"] = True
        end = offset + len(result["results"])
        result["next_offset"] = end if end < total else None
        return _json(result)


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
