from __future__ import annotations

from pathlib import Path
from typing import Any

from ..edit_ops import apply_substring_edit
from .base import EditOutcome, ToolCall, TurnResult


class AnthropicAdapter:
    name: str
    provider: str = "anthropic"
    context_limit: int

    def __init__(
        self,
        model: str = "claude-opus-4-7",
        *,
        context_limit: int = 200_000,
        max_tokens: int = 8_192,
        compact_at_ratio: float = 0.75,
        client: Any | None = None,
    ) -> None:
        self.name = model
        self.context_limit = context_limit
        self.max_tokens = max_tokens
        self.compact_at_ratio = compact_at_ratio
        if client is None:
            from anthropic import Anthropic  # lazy import

            client = Anthropic()
        self.client = client

    def edit_tool_spec(self) -> dict[str, Any]:
        return {
            "name": "edit_file",
            "description": (
                "Replace an exact substring in a UTF-8 file inside the workspace. "
                "Include enough surrounding context to uniquely identify the target."
            ),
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
        return apply_substring_edit(arguments, repo_root, allow_whitespace_fallback=True)

    def should_compact(self, messages: list[dict[str, Any]], last_input_tokens: int) -> bool:
        return last_input_tokens >= int(self.context_limit * self.compact_at_ratio)

    def compact(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        keep = min(len(messages), 8)
        return [
            {
                "role": "user",
                "content": (
                    f"[Compacted {len(messages) - keep} earlier messages. "
                    "Inspect the JSONL transcript on disk if prior rationale is needed.]"
                ),
            },
            *messages[-keep:],
        ]

    def _to_anthropic_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        wire: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role")
            if role == "user":
                text = str(msg.get("content", ""))
                # Merge back-to-back user messages (e.g. a `!` shell result then a prompt).
                if wire and wire[-1]["role"] == "user":
                    prev = wire[-1]["content"]
                    if isinstance(prev, str):
                        wire[-1]["content"] = f"{prev}\n\n{text}"
                    else:
                        prev.append({"type": "text", "text": text})
                else:
                    wire.append({"role": "user", "content": text})
            elif role == "assistant":
                blocks: list[dict[str, Any]] = []
                text = msg.get("content") or ""
                if text:
                    blocks.append({"type": "text", "text": text})
                for tc in msg.get("tool_calls") or []:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc["id"],
                            "name": tc["name"],
                            "input": tc.get("arguments", {}),
                        }
                    )
                if not blocks:
                    blocks.append({"type": "text", "text": "[no output]"})
                wire.append({"role": "assistant", "content": blocks})
            elif role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": msg["tool_call_id"],
                    "content": msg.get("content", ""),
                    "is_error": bool(msg.get("is_error", False)),
                }
                if wire and wire[-1]["role"] == "user" and isinstance(wire[-1]["content"], list):
                    wire[-1]["content"].append(block)
                else:
                    wire.append({"role": "user", "content": [block]})
        return wire

    def _to_anthropic_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "name": t["name"],
                "description": t.get("description", ""),
                "input_schema": t.get("parameters", {"type": "object", "properties": {}}),
            }
            for t in tools
        ]

    def complete(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> TurnResult:
        resp = self.client.messages.create(
            model=self.name,
            max_tokens=self.max_tokens,
            system=system_prompt,
            messages=self._to_anthropic_messages(messages),
            tools=self._to_anthropic_tools(tools),
        )
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(
                    ToolCall(id=block.id, name=block.name, arguments=dict(block.input or {}))
                )
        usage = resp.usage
        return TurnResult(
            text="".join(text_parts),
            reasoning=None,
            tool_calls=tool_calls,
            input_tokens=getattr(usage, "input_tokens", 0),
            output_tokens=getattr(usage, "output_tokens", 0),
            cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0),
        )
