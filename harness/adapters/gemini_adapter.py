from __future__ import annotations

import json
import os
import random
import time
import uuid
from pathlib import Path
from typing import Any

from ..edit_ops import apply_substring_edit
from .base import EditOutcome, OnEvent, ToolCall, TurnResult


def _is_503(exc: Exception) -> bool:
    msg = str(exc)
    return "503" in msg or "UNAVAILABLE" in msg or getattr(exc, "status_code", None) == 503


class GeminiAdapter:
    """Google Gen AI SDK adapter defaulting to gemini-helium with 503 backoff and fallback."""

    name: str
    provider: str = "gemini"
    context_limit: int

    def __init__(
        self,
        model: str = "gemini-helium",
        *,
        fallback_models: tuple[str, ...] = ("gemini-3.8-flash", "gemini-3.5-flash-lite"),
        retries_per_model: int = 3,
        base_delay: float = 1.5,
        max_delay: float = 20.0,
        context_limit: int = 1_000_000,
        max_output_tokens: int = 8_192,
        compact_at_ratio: float = 0.75,
        client: Any | None = None,
    ) -> None:
        # `primary_model` is what we ask for every call; `name` is the model that
        # actually served the last call (recorded as provenance in the transcript).
        self.primary_model = model
        self.name = model
        self.fallback_models = tuple(m for m in fallback_models if m != model)
        self.retries_per_model = retries_per_model
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.context_limit = context_limit
        self.max_output_tokens = max_output_tokens
        self.compact_at_ratio = compact_at_ratio
        self._thought_signatures: dict[str, str] = {}
        if client is None:
            from google import genai  # lazy import

            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            client = genai.Client(api_key=api_key) if api_key else genai.Client()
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

    @staticmethod
    def _extract_thought_signature(part: Any) -> str | None:
        sig = getattr(part, "thought_signature", None)
        if sig:
            return sig
        extra = getattr(part, "extra_content", None)
        if isinstance(extra, dict):
            google_meta = extra.get("google") or {}
            return google_meta.get("thought_signature")
        return None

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

    def _to_gemini_contents(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        contents: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role")
            if role == "user":
                part = {"text": str(msg.get("content", ""))}
                # Merge back-to-back user text messages (e.g. a `!` shell result then a prompt).
                if contents and contents[-1]["role"] == "user" and all(
                    "text" in p for p in contents[-1]["parts"]
                ):
                    contents[-1]["parts"].append(part)
                else:
                    contents.append({"role": "user", "parts": [part]})
            elif role == "assistant":
                parts: list[dict[str, Any]] = []
                text = msg.get("content") or ""
                if text:
                    parts.append({"text": text})
                for tc in msg.get("tool_calls") or []:
                    part: dict[str, Any] = {
                        "function_call": {
                            "name": tc["name"],
                            "args": dict(tc.get("arguments") or {}),
                        }
                    }
                    sig = self._thought_signatures.get(tc["id"])
                    if sig:
                        part["thought_signature"] = sig
                    parts.append(part)
                if not parts:
                    parts.append({"text": "[no output]"})
                contents.append({"role": "model", "parts": parts})
            elif role == "tool":
                part = {
                    "function_response": {
                        "name": msg["name"],
                        "response": {
                            "content": msg.get("content", ""),
                            "is_error": bool(msg.get("is_error", False)),
                        },
                    }
                }
                if contents and contents[-1]["role"] == "user" and all(
                    "function_response" in p for p in contents[-1]["parts"]
                ):
                    contents[-1]["parts"].append(part)
                else:
                    contents.append({"role": "user", "parts": [part]})
        return contents

    def _to_gemini_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        decls = [
            {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("parameters", {"type": "object", "properties": {}}),
            }
            for t in tools
        ]
        return [{"function_declarations": decls}]

    def _generate_with_backoff(self, contents: list[dict[str, Any]], config: dict[str, Any]) -> tuple[str, Any]:
        models = (self.primary_model, *self.fallback_models)
        last_exc: Exception | None = None
        for model_id in models:
            for attempt in range(self.retries_per_model + 1):
                try:
                    resp = self.client.models.generate_content(
                        model=model_id,
                        contents=contents,
                        config=config,
                    )
                    return model_id, resp
                except Exception as exc:
                    last_exc = exc
                    if not _is_503(exc) or attempt == self.retries_per_model:
                        break
                    delay = min(self.max_delay, self.base_delay * (2**attempt)) + random.uniform(0, 0.5)
                    time.sleep(delay)
        assert last_exc is not None
        raise last_exc

    def _stream_with_backoff(
        self, contents: list[dict[str, Any]], config: dict[str, Any]
    ) -> tuple[str, Any]:
        """Return (model_id, iterable_of_chunks). Retries only on the initial call."""
        models = (self.primary_model, *self.fallback_models)
        last_exc: Exception | None = None
        for model_id in models:
            for attempt in range(self.retries_per_model + 1):
                try:
                    stream = self.client.models.generate_content_stream(
                        model=model_id,
                        contents=contents,
                        config=config,
                    )
                    return model_id, stream
                except Exception as exc:
                    last_exc = exc
                    if not _is_503(exc) or attempt == self.retries_per_model:
                        break
                    delay = min(self.max_delay, self.base_delay * (2**attempt)) + random.uniform(0, 0.5)
                    time.sleep(delay)
        assert last_exc is not None
        raise last_exc

    def complete(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_event: OnEvent | None = None,
    ) -> TurnResult:
        config: dict[str, Any] = {
            "system_instruction": system_prompt,
            "max_output_tokens": self.max_output_tokens,
            "tools": self._to_gemini_tools(tools),
            "automatic_function_calling": {"disable": True},
        }
        # Opt-in thinking: safe for Gemini because its tool-use continuity needs
        # only the per-call thought_signature (already round-tripped), not the
        # thought *content*. We display thoughts live as ephemeral UI and never
        # persist them. Set HUMANI_GEMINI_THINKING=0 to disable.
        if os.environ.get("HUMANI_GEMINI_THINKING", "1") != "0":
            config["thinking_config"] = {"include_thoughts": True}
        contents = self._to_gemini_contents(messages)
        use_stream = os.environ.get("HUMANI_STREAM", "1") != "0" and hasattr(
            self.client.models, "generate_content_stream"
        )
        if not use_stream:
            used_model, resp = self._generate_with_backoff(contents, config)
            self.name = used_model
            return self._result_from_response(resp)

        return self._complete_streaming(contents, config, on_event)

    def _complete_streaming(
        self,
        contents: list[dict[str, Any]],
        config: dict[str, Any],
        on_event: OnEvent | None,
    ) -> TurnResult:
        emit = on_event or (lambda _e: None)

        used_model, stream = self._stream_with_backoff(contents, config)
        self.name = used_model
        emit({"kind": "turn_start", "model": used_model})

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        last_usage: Any = None
        stop_reason: str = ""

        for chunk in stream:
            # Usage and finish_reason arrive on later chunks; hold onto whichever
            # is most recent as the authoritative final value.
            usage = getattr(chunk, "usage_metadata", None)
            if usage is not None:
                last_usage = usage
            candidates = getattr(chunk, "candidates", None) or []
            if not candidates:
                continue
            cand0 = candidates[0]
            finish = getattr(cand0, "finish_reason", None)
            if finish:
                stop_reason = str(finish)
            content = getattr(cand0, "content", None)
            if content is None:
                continue
            for part in getattr(content, "parts", None) or []:
                sig = self._extract_thought_signature(part)
                is_thought = bool(getattr(part, "thought", False))
                text = getattr(part, "text", None)
                fc = getattr(part, "function_call", None)

                if is_thought:
                    # Surface for the user as ephemeral display only; never persist.
                    if text:
                        emit({"kind": "thinking", "delta": text})
                    continue

                if text:
                    text_parts.append(text)
                    emit({"kind": "text", "delta": text})

                if fc is not None:
                    call_id = getattr(fc, "id", None) or f"fc_{uuid.uuid4().hex[:8]}"
                    if sig:
                        self._thought_signatures[call_id] = sig
                    args = dict(getattr(fc, "args", None) or {})
                    tool_calls.append(ToolCall(id=call_id, name=fc.name, arguments=args))
                    # Gemini streaming emits the whole function_call in one part,
                    # so we fire start/args/end back-to-back. The formatter buffers
                    # by id and will still render a single line.
                    emit({"kind": "tool_start", "id": call_id, "name": fc.name})
                    emit(
                        {
                            "kind": "tool_args_delta",
                            "id": call_id,
                            "json": json.dumps(args),
                        }
                    )
                    emit({"kind": "tool_end", "id": call_id})

        result = TurnResult(
            text="".join(text_parts),
            reasoning=None,
            tool_calls=tool_calls,
            input_tokens=getattr(last_usage, "prompt_token_count", 0) or 0,
            output_tokens=getattr(last_usage, "candidates_token_count", 0) or 0,
            cache_read_tokens=getattr(last_usage, "cached_content_token_count", 0) or 0,
        )
        emit(
            {
                "kind": "turn_end",
                "stop_reason": stop_reason,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
            }
        )
        return result

    def _result_from_response(self, resp: Any) -> TurnResult:
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        candidates = getattr(resp, "candidates", None) or []
        if candidates and getattr(candidates[0], "content", None):
            for part in getattr(candidates[0].content, "parts", None) or []:
                sig = self._extract_thought_signature(part)
                if getattr(part, "thought", False):
                    # Explicitly drop vendor-hidden thought parts to honor the harness policy
                    continue
                if getattr(part, "text", None):
                    text_parts.append(part.text)
                fc = getattr(part, "function_call", None)
                if fc is not None:
                    call_id = getattr(fc, "id", None) or f"fc_{uuid.uuid4().hex[:8]}"
                    if sig:
                        self._thought_signatures[call_id] = sig
                    tool_calls.append(
                        ToolCall(
                            id=call_id,
                            name=fc.name,
                            arguments=dict(getattr(fc, "args", None) or {}),
                        )
                    )

        usage = getattr(resp, "usage_metadata", None)
        return TurnResult(
            text="".join(text_parts),
            reasoning=None,
            tool_calls=tool_calls,
            input_tokens=getattr(usage, "prompt_token_count", 0) or 0,
            output_tokens=getattr(usage, "candidates_token_count", 0) or 0,
            cache_read_tokens=getattr(usage, "cached_content_token_count", 0) or 0,
        )
