"""Run an independent model turn without starting a second harness loop."""
from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path

from .adapters.base import ModelAdapter, ToolCall
from .transcript import TranscriptStore


_MAX_READ_ROUNDS = 6
_MAX_CALLS_PER_ROUND = 4
_MAX_READ_CHARS = 8_000
_MAX_DIR_ENTRIES = 100
_PRIVATE_DIRS = {".git", ".humani", ".harness_sessions", "subagents"}


def _read_tools() -> list[dict]:
    return [
        {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        }
        for name, description in (
            ("list_directory", "List entries in a workspace-relative directory. Use '.' for the workspace root."),
            ("read_file", "Read the beginning of a workspace-relative UTF-8 text file."),
        )
    ]


def _read_workspace(call: ToolCall, root: Path, private_paths: set[Path]) -> tuple[str, bool]:
    if call.name not in {"read_file", "list_directory"}:
        return "Only read_file and list_directory are available. Describe proposed edits in your reply.", True
    value = call.arguments.get("path")
    if not isinstance(value, str) or not value:
        return "A non-empty workspace-relative path is required.", True
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        return "Use a workspace-relative path without parent traversal.", True

    try:
        target = (root / path).resolve()
        if not target.is_relative_to(root):
            return "Path escapes the workspace.", True
        if (
            _PRIVATE_DIRS.intersection((*path.parts, *target.relative_to(root).parts))
            or any(target.is_relative_to(private) for private in private_paths)
        ):
            return "Harness state and transcripts are not available to subagents.", True
        if call.name == "list_directory":
            if not target.is_dir():
                return "Not a directory.", True
            entries = islice(target.iterdir(), _MAX_DIR_ENTRIES + 1)
            names = sorted(entry.name for entry in entries if entry.name not in _PRIVATE_DIRS)
            suffix = "\n[Listing may be truncated.]" if len(names) >= _MAX_DIR_ENTRIES else ""
            return ("\n".join(names[:_MAX_DIR_ENTRIES]) or "(empty listing)") + suffix, False
        if not target.is_file():
            return "Not a regular file.", True
        with target.open(encoding="utf-8") as stream:
            content = stream.read(_MAX_READ_CHARS + 1)
        if len(content) > _MAX_READ_CHARS:
            content = content[:_MAX_READ_CHARS] + "\n[File output truncated.]"
        return content, False
    except (OSError, ValueError, RuntimeError) as exc:
        return f"Could not access path: {exc}", True


@dataclass
class SubagentResult:
    session_id: str
    transcript_path: Path
    text: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None


def spawn_subagent(
    *,
    adapter: ModelAdapter,
    system_prompt: str,
    user_prompt: str,
    transcript_dir: Path,
    parent_transcript: TranscriptStore | None = None,
    workspace_root: Path | None = None,
) -> SubagentResult:
    """Run an isolated, synchronous child session.

    Without a workspace, the child gets one text-only completion. With a
    workspace, it gets a bounded read-only tool loop. Supply a separate
    adapter if the parent's adapter holds session state.
    """
    session_id = f"sub-{uuid.uuid4().hex}"
    result = SubagentResult(session_id, transcript_dir / f"{session_id}.jsonl")
    provenance = {"provider": adapter.provider, "model": adapter.name}
    message = {"role": "user", "content": user_prompt}

    try:
        child = TranscriptStore(result.transcript_path, session_id=session_id)
        child.append("turn", {"message": message}, **provenance)

        try:
            root = workspace_root.resolve() if workspace_root is not None else None
            private_paths = {result.transcript_path.resolve()}
            if parent_transcript is not None:
                private_paths.add(parent_transcript.path.resolve())
            messages = [message]
            read_tools = _read_tools() if root is not None else []
            for round_index in range(_MAX_READ_ROUNDS + 1):
                final_report = round_index == _MAX_READ_ROUNDS
                tools = [] if final_report else read_tools
                if final_report:
                    reminder = {
                        "role": "user",
                        "content": (
                            "The workspace read budget is exhausted. No more tools are available. "
                            "Report your findings to the parent agent now, using the files already read. "
                            "Say what you could not verify. Do not request another tool call."
                        ),
                    }
                    messages.append(reminder)
                    child.append("turn", {"message": reminder}, **provenance)
                turn = adapter.complete(system_prompt, messages, tools)
                result.input_tokens += turn.input_tokens
                result.output_tokens += turn.output_tokens
                reply = {"role": "assistant", "content": turn.text}
                if final_report and (
                    turn.tool_calls or not turn.text.strip() or "<tool_call>" in turn.text.lower()
                ):
                    child.append("turn", {"message": reply}, **provenance)
                    raise RuntimeError("Subagent read budget exhausted without a final report")
                if root is None or not turn.tool_calls:
                    result.text = turn.text
                    child.append("turn", {"message": reply}, **provenance)
                    break
                if len(turn.tool_calls) > _MAX_CALLS_PER_ROUND:
                    raise RuntimeError("Subagent requested too many reads in one turn")
                reply["tool_calls"] = [asdict(call) for call in turn.tool_calls]
                child.append("turn", {"message": reply}, **provenance)
                messages.append(reply)
                for call in turn.tool_calls:
                    content, is_error = _read_workspace(call, root, private_paths)
                    payload = {
                        "tool_call_id": call.id,
                        "name": call.name,
                        "content": content,
                        "is_error": is_error,
                    }
                    child.append("tool_result", payload, **provenance)
                    messages.append({"role": "tool", **payload})
        except Exception as exc:
            result.error = f"{type(exc).__name__}: {exc}"
            child.append(
                "turn",
                {"message": {"role": "assistant", "content": f"[subagent error: {result.error}]"}},
                **provenance,
            )
        if parent_transcript is not None:
            parent_transcript.append(
                "subagent_spawn",
                {
                    "child_session_id": session_id,
                    "child_transcript_path": str(result.transcript_path),
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "error": result.error,
                },
                **provenance,
            )
    except OSError as exc:
        error = f"Could not write subagent transcript: {exc}"
        result.error = f"{result.error}; {error}" if result.error else error
    return result
