"""OpenAI adapter using the Responses API.

Defaults to `gpt-5` and streams via the official SDK. Reasoning models
(gpt-5, o-series) emit encrypted reasoning items that must be round-tripped
back on the next turn to preserve chain-of-thought continuity across tool
calls -- the analogue of Gemini's `thought_signature`. We store those
encrypted blobs in-adapter keyed by the tool-call id that followed them
(or by assistant turn index if no tool call followed), and splice them back
into the next request. We never persist the opaque encrypted bytes to the
on-disk transcript, and the harness policy against showing hidden reasoning
to the user is honored: only `reasoning.summary` text is surfaced as
`thinking` progress events.

Env knobs:
  OPENAI_API_KEY          standard SDK key
  OPENAI_BASE_URL         override endpoint (Azure, local proxies, LiteLLM)
  HUMANI_OPENAI_REASONING set to "0" to disable reasoning entirely
  HUMANI_OPENAI_EFFORT    low|medium|high (default "medium")
  HUMANI_STREAM           "0" forces non-streaming (same semantics as other adapters)
"""
from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

from ..edit_ops import apply_substring_edit
from .base import EditOutcome, OnEvent, ToolCall, TurnResult


class OpenAIAdapter:
    name: str
    provider: str = "openai"
    context_limit: int

    def __init__(
        self,
        model: str = "gpt-5",
        *,
        context_limit: int = 400_000,
        max_output_tokens: int = 8_192,
        compact_at_ratio: float = 0.75,
        reasoning_effort: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.name = model
        self.context_limit = context_limit
        self.max_output_tokens = max_output_tokens
        self.compact_at_ratio = compact_at_ratio
        # Effort is only meaningful for reasoning-capable models; the Responses
        # API ignores it for the rest. Explicit kwarg beats env beats default.
        self.reasoning_effort = (
            reasoning_effort
            or os.environ.get("HUMANI_OPENAI_EFFORT")
            or "medium"
        ).strip().lower()
        # Encrypted reasoning blobs, keyed by the tool_call id they must
        # precede on the next turn. The Responses API requires reasoning
        # items to appear immediately before the function_call they belong
        # to (or at the end of the turn if none did). We drop the key from
        # the map once it's been spliced back in -- a reasoning blob is
        # single-use.
        self._reasoning_by_tool_id: dict[str, list[dict[str, Any]]] = {}
        # Reasoning items that preceded no tool call (plain-text turns);
        # keyed by a synthetic turn marker. See `_to_openai_input`.
        self._trailing_reasoning: list[dict[str, Any]] = []

        if client is None:
            from openai import OpenAI  # lazy import

            kwargs: dict[str, Any] = {}
            base = os.environ.get("OPENAI_BASE_URL")
            if base:
                kwargs["base_url"] = base
            client = OpenAI(**kwargs)
        self.client = client

    # ---- harness protocol --------------------------------------------------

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
        # Compaction drops our cached reasoning blobs too: the tool_use ids
        # they were keyed to are about to disappear from the wire history,
        # and the Responses API would reject a reasoning item that doesn't
        # immediately precede a matching function_call anyway.
        self._reasoning_by_tool_id.clear()
        self._trailing_reasoning = []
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

    # ---- wire conversion ---------------------------------------------------

    def _to_openai_input(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert the harness message stream to Responses API `input` items.

        The Responses API takes a flat list of typed items: `message`,
        `function_call`, `function_call_output`, and `reasoning`. We walk
        the harness messages and emit items in order, splicing any cached
        encrypted reasoning blob in immediately before the function_call it
        was attached to on the turn that produced it.
        """
        items: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role")
            if role == "user":
                items.append(
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": str(msg.get("content", ""))}],
                    }
                )
            elif role == "assistant":
                text = msg.get("content") or ""
                tcs = msg.get("tool_calls") or []
                if text:
                    items.append(
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": text}],
                        }
                    )
                for tc in tcs:
                    # Splice cached reasoning directly before the function_call.
                    cached = self._reasoning_by_tool_id.pop(tc["id"], None)
                    if cached:
                        items.extend(cached)
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": tc["id"],
                            "name": tc["name"],
                            "arguments": json.dumps(tc.get("arguments") or {}),
                        }
                    )
                # Reasoning that trailed a text-only turn (no function_call to
                # anchor it) goes at the end of the assistant turn. We only
                # ever have one such bucket at a time: next turn consumes it.
                if not tcs and self._trailing_reasoning:
                    items.extend(self._trailing_reasoning)
                    self._trailing_reasoning = []
            elif role == "tool":
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": msg["tool_call_id"],
                        "output": str(msg.get("content", "")),
                    }
                )
        return items

    def _to_openai_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("parameters", {"type": "object", "properties": {}}),
            }
            for t in tools
        ]

    def _reasoning_config(self) -> dict[str, Any] | None:
        if os.environ.get("HUMANI_OPENAI_REASONING", "1") == "0":
            return None
        # `summary: auto` asks the API to return a human-readable summary of
        # reasoning alongside the encrypted blob we round-trip. We surface
        # the summary as `thinking` progress; the blob stays adapter-side.
        return {"effort": self.reasoning_effort, "summary": "auto"}

    # ---- completion --------------------------------------------------------

    def complete(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_event: OnEvent | None = None,
    ) -> TurnResult:
        kwargs: dict[str, Any] = {
            "model": self.name,
            "instructions": system_prompt,
            "input": self._to_openai_input(messages),
            "tools": self._to_openai_tools(tools),
            "max_output_tokens": self.max_output_tokens,
            # Ask the API to return encrypted reasoning items we can echo
            # back next turn. Without this, reasoning items come back with
            # no `encrypted_content` and can't be round-tripped.
            "include": ["reasoning.encrypted_content"],
            "store": False,
        }
        reasoning = self._reasoning_config()
        if reasoning:
            kwargs["reasoning"] = reasoning

        use_stream = os.environ.get("HUMANI_STREAM", "1") != "0" and hasattr(
            self.client.responses, "stream"
        )
        if not use_stream:
            resp = self.client.responses.create(**kwargs)
            return self._result_from_response(resp, on_event=on_event)
        return self._complete_streaming(kwargs, on_event)

    def _complete_streaming(
        self, kwargs: dict[str, Any], on_event: OnEvent | None
    ) -> TurnResult:
        emit = on_event or (lambda _e: None)
        emit({"kind": "turn_start", "model": self.name})

        # The SDK's stream helper handles SSE framing and gives us typed
        # events plus a `get_final_response()` for the authoritative result.
        with self.client.responses.stream(**kwargs) as stream:
            # Tool-call id lookup: function_call items arrive with an `item_id`
            # on `response.output_item.added` and an `arguments.delta` event
            # fires chunks against the same item_id. We bridge item_id ->
            # call_id so progress events carry the id the loop will use.
            item_id_to_call_id: dict[str, str] = {}
            item_id_to_name: dict[str, str] = {}

            for event in stream:
                etype = getattr(event, "type", "") or ""
                if etype == "response.output_item.added":
                    item = getattr(event, "item", None)
                    itype = getattr(item, "type", None)
                    if itype == "function_call":
                        item_id = getattr(item, "id", "") or ""
                        call_id = getattr(item, "call_id", "") or f"call_{uuid.uuid4().hex[:8]}"
                        name = getattr(item, "name", "") or ""
                        item_id_to_call_id[item_id] = call_id
                        item_id_to_name[item_id] = name
                        emit({"kind": "tool_start", "id": call_id, "name": name})
                elif etype == "response.output_text.delta":
                    emit({"kind": "text", "delta": getattr(event, "delta", "") or ""})
                elif etype == "response.function_call_arguments.delta":
                    item_id = getattr(event, "item_id", "") or ""
                    call_id = item_id_to_call_id.get(item_id, "")
                    emit(
                        {
                            "kind": "tool_args_delta",
                            "id": call_id,
                            "json": getattr(event, "delta", "") or "",
                        }
                    )
                elif etype == "response.output_item.done":
                    item = getattr(event, "item", None)
                    if getattr(item, "type", None) == "function_call":
                        item_id = getattr(item, "id", "") or ""
                        call_id = item_id_to_call_id.get(item_id, "")
                        if call_id:
                            emit({"kind": "tool_end", "id": call_id})
                elif etype == "response.reasoning_summary_text.delta":
                    # Human-readable reasoning summary; ephemeral display only.
                    emit({"kind": "thinking", "delta": getattr(event, "delta", "") or ""})

            final = stream.get_final_response()

        result = self._result_from_response(final, on_event=None)
        emit(
            {
                "kind": "turn_end",
                "stop_reason": getattr(final, "status", "") or "",
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
            }
        )
        return result

    def _result_from_response(self, resp: Any, *, on_event: OnEvent | None) -> TurnResult:
        """Walk `resp.output` once, extracting text, tool calls, and caching
        encrypted reasoning items so the next turn can echo them back."""
        emit = on_event or (lambda _e: None)
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        # A reasoning item appears in `output` immediately before the
        # function_call(s) it anchored. Buffer it; attach when we see the
        # next function_call. Any unattached reasoning at the end of a
        # text-only turn goes into `_trailing_reasoning`.
        pending_reasoning: list[dict[str, Any]] = []

        for item in getattr(resp, "output", None) or []:
            itype = getattr(item, "type", None)
            if itype == "reasoning":
                # Keep the raw item shape (as a dict) so we can echo it back
                # verbatim next turn. The SDK models expose `.model_dump()`;
                # fall back to attribute copy for plain dicts/tests.
                dumped = (
                    item.model_dump(exclude_none=True)
                    if hasattr(item, "model_dump")
                    else dict(item)
                )
                # Surface summary text as `thinking` for the non-streaming path.
                for s in (dumped.get("summary") or []):
                    stext = s.get("text") if isinstance(s, dict) else None
                    if stext:
                        emit({"kind": "thinking", "delta": stext})
                pending_reasoning.append(dumped)
            elif itype == "message":
                for c in getattr(item, "content", None) or []:
                    ctype = getattr(c, "type", None)
                    if ctype == "output_text":
                        text_parts.append(getattr(c, "text", "") or "")
                        if on_event is not None:
                            emit({"kind": "text", "delta": getattr(c, "text", "") or ""})
            elif itype == "function_call":
                call_id = getattr(item, "call_id", "") or f"call_{uuid.uuid4().hex[:8]}"
                name = getattr(item, "name", "") or ""
                raw_args = getattr(item, "arguments", "") or ""
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except json.JSONDecodeError:
                    args = {}
                if not isinstance(args, dict):
                    args = {}
                tool_calls.append(ToolCall(id=call_id, name=name, arguments=args))
                if pending_reasoning:
                    # Attach the buffered reasoning to this tool_use id so
                    # the next `_to_openai_input` call splices it back in
                    # right before the function_call.
                    self._reasoning_by_tool_id[call_id] = pending_reasoning
                    pending_reasoning = []

        if pending_reasoning:
            # Text-only turn; reasoning has no function_call to anchor to.
            self._trailing_reasoning = pending_reasoning

        usage = getattr(resp, "usage", None)
        return TurnResult(
            text="".join(text_parts),
            reasoning=None,
            tool_calls=tool_calls,
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            cache_read_tokens=(
                getattr(getattr(usage, "input_tokens_details", None), "cached_tokens", 0) or 0
            ),
        )
