from __future__ import annotations

import difflib
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Literal

if TYPE_CHECKING:
    from .transcript import TranscriptEvent


@dataclass
class EditOutcome:
    applied: bool
    path: Path
    unified_diff: str
    match_mode: Literal["exact", "whitespace", "fuzzy", "patch", "create", "none"]
    error: str | None = None
    before: str | None = None  # None for a newly created file.
    after_digest: str | None = None


def resolve_in_repo(rel_path: str, repo_root: Path) -> Path:
    """Resolve `rel_path` under `repo_root`, refusing anything that escapes it."""
    root = repo_root.resolve()
    target = (root / rel_path).resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"Path escapes workspace root: {rel_path}")
    return target


def whitespace_replace(content: str, old: str, new: str) -> tuple[str, bool]:
    """Collapse-whitespace-equivalent single-match replacement. Returns (new_content, applied)."""
    old_lines = old.splitlines()
    content_lines = content.splitlines()
    if not old_lines or len(old_lines) > len(content_lines):
        return content, False
    norm_old = [" ".join(line.split()) for line in old_lines]
    matches = [
        i
        for i in range(len(content_lines) - len(old_lines) + 1)
        if [" ".join(line.split()) for line in content_lines[i : i + len(old_lines)]] == norm_old
    ]
    if len(matches) != 1:
        return content, False
    idx = matches[0]
    trailing_nl = content.endswith("\n")
    updated_lines = content_lines[:idx] + new.splitlines() + content_lines[idx + len(old_lines) :]
    return "\n".join(updated_lines) + ("\n" if trailing_nl else ""), True


def apply_substring_edit(
    arguments: dict[str, Any],
    repo_root: Path,
    *,
    allow_whitespace_fallback: bool = True,
) -> EditOutcome:
    """Apply the harness's substring edit and report the outcome."""
    rel_path = arguments["path"]
    old_str = arguments["old_string"]
    new_str = arguments["new_string"]

    try:
        target = resolve_in_repo(rel_path, repo_root)
    except (OSError, RuntimeError, ValueError) as exc:
        return EditOutcome(False, Path(rel_path), "", "none", str(exc))

    if old_str == "":
        # Resolve the parent for containment, but keep the final component
        # so exclusive creation rejects existing files and dangling symlinks.
        requested = repo_root / rel_path
        try:
            parent = resolve_in_repo(str(requested.parent.resolve()), repo_root)
            destination = parent / requested.name
            with destination.open("x", encoding="utf-8", newline="") as file:
                file.write(new_str)
        except (OSError, RuntimeError, ValueError) as exc:
            return EditOutcome(False, target, "", "none", str(exc))
        diff = "".join(difflib.unified_diff(
            [], new_str.splitlines(keepends=True),
            fromfile="/dev/null", tofile=f"b/{rel_path}",
        ))
        return EditOutcome(True, destination, diff, "create",
                           after_digest=sha256(new_str.encode("utf-8")).hexdigest())

    if not target.is_file():
        return EditOutcome(False, target, "", "none", f"File not found: {rel_path}")

    original = target.read_bytes().decode("utf-8")
    before = original.replace("\r\n", "\n").replace("\r", "\n")
    if old_str and old_str in before:
        if before.count(old_str) > 1:
            return EditOutcome(False, target, "", "none", "old_string matched multiple locations")
        after = before.replace(old_str, new_str, 1)
        mode = "exact"
    elif allow_whitespace_fallback:
        after, ok = whitespace_replace(before, old_str, new_str)
        if not ok:
            return EditOutcome(False, target, "", "none", "No unique exact or whitespace match")
        mode = "whitespace"
    else:
        return EditOutcome(False, target, "", "none", "old_string must be non-empty and unique")

    diff = "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
        )
    )
    data = after.encode("utf-8")
    target.write_bytes(data)
    return EditOutcome(True, target, diff, mode, before=original,
                       after_digest=sha256(data).hexdigest())


@dataclass(frozen=True)
class UndoFile:
    path: Path
    current: bytes
    restored: bytes | None


def _read_undo_target(path: Path, root: Path) -> bytes:
    if (not path.is_absolute() or path.resolve() != path or root not in path.parents
            or any(part.lower() == ".git" for part in path.relative_to(root).parts)):
        raise ValueError(f"Unsafe undo path: {str(path)!r}")
    if not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f"Undo target is not a regular file with a single hard link: {str(path)!r}")
    return path.read_bytes()


def plan_undo(events: Iterable[TranscriptEvent], root: Path) -> tuple[str, list[UndoFile]]:
    """Select the latest edit turn and verify every reversal before writing."""
    turn_id = latest_id = None
    edits: list[TranscriptEvent] = []
    undone = set()
    for event in events:
        payload = event.payload
        if (event.kind == "turn" and payload.get("message", {}).get("role") == "user"
                and not any(payload.get(key) for key in
                            ("startup_rules", "status_recovery", "scratchpad_recovery",
                             "edit_followup", "tool_followup"))):
            turn_id = event.event_id
        elif event.kind == "edit" and payload.get("applied") and turn_id is not None:
            if turn_id != latest_id:
                latest_id, edits = turn_id, []
            edits.append(event)
        elif event.kind == "undo":
            undone.add(payload.get("turn_id"))
    if latest_id is None:
        raise ValueError("No file edits to undo in this session.")
    if latest_id in undone:
        raise ValueError("The latest edit turn has already been undone.")

    root = root.resolve()
    files: dict[Path, UndoFile] = {}
    for event in reversed(edits):
        payload = event.payload
        before = payload.get("before")
        digest = payload.get("after_digest")
        if not isinstance(digest, str) or (before is None and payload.get("match_mode") != "create"):
            raise ValueError("The latest edit turn predates undo tracking.")
        path = Path(payload["path"])
        entry = files.get(path)
        current = entry.restored if entry is not None else _read_undo_target(path, root)
        if current is None or sha256(current).hexdigest() != digest:
            raise ValueError(f"File changed since Humani edited it: {str(path)!r}")
        files[path] = UndoFile(path, entry.current if entry else current,
                               before.encode("utf-8") if before is not None else None)
    return latest_id, list(files.values())


def preview_undo(files: list[UndoFile], root: Path) -> str:
    parts = []
    for file in files:
        label = repr(str(file.path.relative_to(root.resolve())))
        changes = difflib.unified_diff(
            file.current.decode("utf-8").splitlines(),
            (file.restored or b"").decode("utf-8").splitlines(),
            fromfile=label, tofile="/dev/null" if file.restored is None else label, lineterm="",
        )
        parts.append("\n".join(changes) or (f"Delete {label}" if file.restored is None else
                                              f"Restore exact bytes in {label} (line endings or metadata-only diff)"))
    preview = "\n".join(parts)
    return "".join(ch if ch.isprintable() or ch in "\n\t" else ascii(ch)[1:-1]
                   for ch in preview)


def apply_undo(files: list[UndoFile], root: Path) -> None:
    """Recheck the entire preview after confirmation before touching any file."""
    root = root.resolve()
    for file in files:
        if _read_undo_target(file.path, root) != file.current:
            raise ValueError(f"File changed after the preview: {str(file.path)!r}")
    completed = []
    try:
        for file in files:
            if file.restored is None:
                file.path.unlink()
            else:
                # Track the file before writing so even a short write is recoverable.
                completed.append(file)
                file.path.write_bytes(file.restored)
                continue
            completed.append(file)
    except OSError as exc:
        failures = []
        for file in reversed(completed):
            try:
                if file.restored is None:
                    with file.path.open("xb") as handle:
                        handle.write(file.current)
                else:
                    file.path.write_bytes(file.current)
            except OSError as rollback_error:
                failures.append(str(rollback_error))
        if failures:
            raise OSError(f"Undo failed ({exc}); rollback incomplete: {'; '.join(failures)}") from exc
        raise
