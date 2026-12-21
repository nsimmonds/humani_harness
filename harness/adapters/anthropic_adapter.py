from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ..edit_ops import apply_substring_edit
from .base import EditOutcome, OnEvent, ToolCall, TurnResult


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
        on_event: OnEvent | None = None,
    ) -> TurnResult:
        kwargs = dict(
            model=self.name,
            max_tokens=self.max_tokens,
            system=system_prompt,
            messages=self._to_anthropic_messages(messages),
            tools=self._to_anthropic_tools(tools),
        )
        # Non-streaming fallback: useful when HUMANI_STREAM=0 is set, when the
        # SDK lacks `messages.stream`, or when there is no progress listener and
        # the caller prefers the simpler code path.
        use_stream = os.environ.get("HUMANI_STREAM", "1") != "0" and hasattr(
            self.client.messages, "stream"
        )
        if not use_stream:
            resp = self.client.messages.create(**kwargs)
            return self._result_from_message(resp)

        return self._complete_streaming(kwargs, on_event)

    def _complete_streaming(
        self, kwargs: dict[str, Any], on_event: OnEvent | None
    ) -> TurnResult:
        emit = on_event or (lambda _e: None)
        emit({"kind": "turn_start", "model": self.name})

        # The SDK's stream helper handles SSE accumulation; we tap events as
        # they arrive to drive progress, then use `get_final_message()` as the
        # authoritative result so we don't reinvent block reassembly.
        with self.client.messages.stream(**kwargs) as stream:
            for event in stream:
                etype = getattr(event, "type", None)
                if etype == "content_block_start":
                    block = getattr(event, "content_block", None)
                    btype = getattr(block, "type", None)
                    if btype == "tool_use":
                        emit(
                            {
                                "kind": "tool_start",
                                "id": getattr(block, "id", "") or "",
                                "name": getattr(block, "name", "") or "",
                            }
                        )
                    elif btype == "thinking":
                        # Begin a thinking block; deltas follow.
                        pass
                elif etype == "content_block_delta":
                    delta = getattr(event, "delta", None)
                    dtype = getattr(delta, "type", None)
                    if dtype == "text_delta":
                        emit({"kind": "text", "delta": getattr(delta, "text", "") or ""})
                    elif dtype == "input_json_delta":
                        # `index` identifies which content block this chunk
                        # belongs to; we need the matching tool_use id.
                        tid = self._tool_id_for_index(
                            stream, getattr(event, "index", None)
                        )
                        emit(
                            {
                                "kind": "tool_args_delta",
                                "id": tid or "",
                                "json": getattr(delta, "partial_json", "") or "",
                            }
                        )
                    elif dtype == "thinking_delta":
                        emit(
                            {
                                "kind": "thinking",
                                "delta": getattr(delta, "thinking", "") or "",
                            }
                        )
                elif etype == "content_block_stop":
                    tid = self._tool_id_for_index(
                        stream, getattr(event, "index", None)
                    )
                    if tid:
                        emit({"kind": "tool_end", "id": tid})

            final = stream.get_final_message()

        result = self._result_from_message(final)
        emit(
            {
                "kind": "turn_end",
                "stop_reason": getattr(final, "stop_reason", "") or "",
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
            }
        )
        return result

    @staticmethod
    def _tool_id_for_index(stream: Any, index: int | None) -> str | None:
        """Look up the tool_use block id for a given content-block index.

        The SDK's stream object exposes the in-progress message as
        `current_message_snapshot`; its `content[index]` is the partially-built
        block. For older SDK versions we fall back to `None`.
        """
        if index is None:
            return None
        snapshot = getattr(stream, "current_message_snapshot", None)
        if snapshot is None:
            return None
        content = getattr(snapshot, "content", None) or []
        if index >= len(content):
            return None
        block = content[index]
        if getattr(block, "type", None) == "tool_use":
            return getattr(block, "id", None)
        return None

    def _result_from_message(self, message: Any) -> TurnResult:
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in getattr(message, "content", None) or []:
            btype = getattr(block, "type", None)
            if btype == "text":
                text_parts.append(getattr(block, "text", "") or "")
            elif btype == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=getattr(block, "id", "") or "",
                        name=getattr(block, "name", "") or "",
                        arguments=dict(getattr(block, "input", None) or {}),
                    )
                )
            # `thinking` blocks are intentionally dropped: harness policy forbids
            # persisting opaque reasoning or feeding it back to the model.
        usage = getattr(message, "usage", None)
        return TurnResult(
            text="".join(text_parts),
            reasoning=None,
            tool_calls=tool_calls,
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
        )
