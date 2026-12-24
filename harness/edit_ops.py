from __future__ import annotations

import difflib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .tool_registry import model_tool


EDIT_TOOL_NAME = "edit_file"


@model_tool(
    name=EDIT_TOOL_NAME,
    brief="Create a workspace file or replace text in one.",
)
def edit_tool_spec() -> dict[str, Any]:
    return {
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "UTF-8 file relative to the workspace root."},
                "old_string": {
                    "type": "string",
                    "description": "Unique exact text to replace. Use an empty string to create a new file (parent directory must exist).",
                },
                "new_string": {"type": "string"},
            },
            "required": ["path", "old_string", "new_string"],
        },
    }


@dataclass
class EditOutcome:
    applied: bool
    path: Path
    unified_diff: str
    match_mode: Literal["exact", "whitespace", "fuzzy", "patch", "create", "none"]
    error: str | None = None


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
        return EditOutcome(True, destination, diff, "create")

    if not target.is_file():
        return EditOutcome(False, target, "", "none", f"File not found: {rel_path}")

    before = target.read_text(encoding="utf-8")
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
    target.write_text(after, encoding="utf-8")
    return EditOutcome(True, target, diff, mode)
