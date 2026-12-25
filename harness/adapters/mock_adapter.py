from __future__ import annotations

import json
from typing import Any

from .base import OnEvent, TurnResult


class MockAdapter:
    """Deterministic zero-cost adapter for testing loop, edits, and compaction."""

    provider: str = "mock"
    context_limit: int = 8_000

    def __init__(self, scripted_turns: list[TurnResult], name: str = "mock-1") -> None:
        self.name = name
        self._turns = list(scripted_turns)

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
        on_event: OnEvent | None = None,
    ) -> TurnResult:
        if not self._turns:
            result = TurnResult(text="<scratchpad>\nunneeded this turn\n</scratchpad>\nDone (mock exhausted).")
        else:
            result = self._turns.pop(0)
        if on_event is not None:
            self._emit_synthetic_events(result, on_event)
        return result

    def _emit_synthetic_events(self, result: TurnResult, on_event: OnEvent) -> None:
        """Synthesise a plausible streaming sequence from a scripted TurnResult.

        Keeps tests deterministic without adding a parallel scripted-events
        field. The exact chunking is irrelevant; order is what callers assert on.
        """
        on_event({"kind": "turn_start", "model": self.name})
        if result.text:
            on_event({"kind": "text", "delta": result.text})
        for tc in result.tool_calls:
            on_event({"kind": "tool_start", "id": tc.id, "name": tc.name})
            on_event(
                {
                    "kind": "tool_args_delta",
                    "id": tc.id,
                    "json": json.dumps(tc.arguments or {}),
                }
            )
            on_event({"kind": "tool_end", "id": tc.id})
        on_event(
            {
                "kind": "turn_end",
                "stop_reason": "tool_use" if result.tool_calls else "end_turn",
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
            }
        )
