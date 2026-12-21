from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class TurnResult:
    text: str = ""
    reasoning: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0


@dataclass
class EditOutcome:
    applied: bool
    path: Path
    unified_diff: str
    match_mode: Literal["exact", "whitespace", "fuzzy", "patch", "none"]
    error: str | None = None


class ModelAdapter(Protocol):
    name: str
    provider: str
    context_limit: int

    def edit_tool_spec(self) -> dict[str, Any]:
        ...

    def apply_edit(self, arguments: dict[str, Any], repo_root: Path) -> EditOutcome:
        ...

    def should_compact(self, messages: list[dict[str, Any]], last_input_tokens: int) -> bool:
        ...

    def compact(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        ...

    def complete(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> TurnResult:
        ...
