from __future__ import annotations

from pathlib import Path
from typing import Any

from ..edit_ops import apply_substring_edit
from .base import EditOutcome, TurnResult


class MockAdapter:
    """Deterministic zero-cost adapter for testing loop, edits, and compaction."""

    provider: str = "mock"
    context_limit: int = 8_000

    def __init__(self, scripted_turns: list[TurnResult], name: str = "mock-1") -> None:
        self.name = name
        self._turns = list(scripted_turns)

    def edit_tool_spec(self) -> dict[str, Any]:
        return {
            "name": "edit_file",
            "description": "Replace exact substring in a UTF-8 file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        }

    def apply_edit(self, arguments: dict[str, Any], repo_root: Path) -> EditOutcome:
        return apply_substring_edit(arguments, repo_root, allow_whitespace_fallback=False)

    def should_compact(self, messages: list[dict[str, Any]], last_input_tokens: int) -> bool:
        return last_input_tokens >= int(self.context_limit * 0.9)

    def compact(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        keep = min(len(messages), 4)
        return [
            {"role": "user", "content": f"[Compacted {len(messages) - keep} earlier messages]"},
            *messages[-keep:],
        ]

    def complete(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> TurnResult:
        if not self._turns:
            return TurnResult(text="Done (mock exhausted).")
        return self._turns.pop(0)
