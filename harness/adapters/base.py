from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Protocol


# Vendor-neutral progress event. Adapters emit these via `on_event` while
# streaming so the UI can surface live feedback. They are NEVER persisted to
# the transcript and NEVER fed back to the model on subsequent turns.
#
# Known `kind` values:
#   turn_start       {"model": str}
#   text             {"delta": str}            assistant preamble/narration
#   thinking         {"delta": str}            ephemeral reasoning (display only)
#   tool_start       {"id": str, "name": str}
#   tool_args_delta  {"id": str, "json": str}  partial JSON string for args
#   tool_end         {"id": str}
#   turn_end         {"stop_reason": str, "input_tokens": int, "output_tokens": int}
ProgressEvent = dict[str, Any]
OnEvent = Callable[[ProgressEvent], None]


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
        on_event: OnEvent | None = None,
    ) -> TurnResult:
        ...
