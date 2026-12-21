"""Ollama adapter for open-weight models (qwen, llama, mistral, deepseek, gemma, ...).

Talks to a local Ollama server over HTTP: default `http://127.0.0.1:11434`,
override with `OLLAMA_HOST`. Optional bearer token via `OLLAMA_TOKEN` for
remote deployments behind a reverse proxy; Ollama itself has no auth, so
the token is only sent if something in front of it asks for one.

Streams `/api/chat` as NDJSON so `text` deltas reach the progress formatter
live. Tool calls in Ollama's JSON tool protocol come in the final chunk and
are surfaced as `ToolCall` objects.

Pull a model first on the host: `ollama pull qwen3:8b`.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from ..edit_ops import apply_substring_edit
from .base import EditOutcome, OnEvent, ToolCall, TurnResult


_DEFAULT_HOST = "http://127.0.0.1:11434"


class OllamaAdapter:
    name: str
    provider: str = "ollama"
    context_limit: int

    def __init__(
        self,
        model: str = "qwen3:8b",
        *,
        host: str | None = None,
        token: str | None = None,
        think: bool = False,
        context_limit: int = 32_768,
        max_output_tokens: int = 4096,
        compact_at_ratio: float = 0.75,
        timeout_seconds: int = 600,
    ) -> None:
        self.name = model
        self.host = (host or os.environ.get("OLLAMA_HOST") or _DEFAULT_HOST).rstrip("/")
        # Allow bare "host:port" in OLLAMA_HOST (Ollama's CLI accepts that).
        if "://" not in self.host:
            self.host = f"http://{self.host}"
        # Optional bearer token for a protected deployment (e.g. Ollama
        # behind nginx / Caddy with Authorization-header auth). None means
        # no Authorization header, which matches an un-fronted Ollama.
        self.token = token if token is not None else os.environ.get("OLLAMA_TOKEN") or None
        # Qwen3 (and some other models) default to emitting lots of hidden
        # `<think>` tokens before any content. Ollama surfaces that in a
        # separate `thinking` field; the API lets you disable it with
        # `think: false`. We default to off: the harness already asks for
        # visible <scratchpad> reasoning and a tool-use workflow shouldn't
        # burn its whole output budget on silent reasoning that then times
        # out at the length cap. Set `think=True` (or OLLAMA_THINK=1) to
        # re-enable. When on, thinking deltas are emitted as `thinking`
        # progress events so the UI can show them.
        env_think = (os.environ.get("OLLAMA_THINK") or "").strip().lower()
        self.think = think if env_think == "" else env_think in ("1", "true", "yes", "on")
        self.context_limit = context_limit
        self.max_output_tokens = max_output_tokens
        self.compact_at_ratio = compact_at_ratio
        self.timeout_seconds = timeout_seconds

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

    # ---- wire conversion ---------------------------------------------------

    def _to_ollama_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        wire: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role")
            if role == "user":
                wire.append({"role": "user", "content": str(msg.get("content", ""))})
            elif role == "assistant":
                out: dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.get("content") or "",
                }
                tcs = msg.get("tool_calls") or []
                if tcs:
                    out["tool_calls"] = [
                        {
                            "function": {
                                "name": tc["name"],
                                "arguments": dict(tc.get("arguments") or {}),
                            }
                        }
                        for tc in tcs
                    ]
                wire.append(out)
            elif role == "tool":
                # Ollama expects tool results as role=tool with the function
                # name alongside the content.
                wire.append(
                    {
                        "role": "tool",
                        "content": msg.get("content", ""),
                        "name": msg.get("name", ""),
                    }
                )
        return wire

    def _to_ollama_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("parameters", {"type": "object", "properties": {}}),
                },
            }
            for t in tools
        ]

    # ---- HTTP + streaming --------------------------------------------------

    def _post_stream(self, payload: dict[str, Any]):
        """Open the streaming POST to /api/chat. Caller iterates lines."""
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=data,
            headers=headers,
            method="POST",
        )
        try:
            return urllib.request.urlopen(req, timeout=self.timeout_seconds)
        except urllib.error.HTTPError as exc:
            # Server responded, but non-2xx. The useful text (e.g. "model
            # 'qwen3:8b' not found, try pulling it first") is in the body.
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace").strip()
            except Exception:
                pass
            detail = ""
            try:
                detail = json.loads(body).get("error", "") if body else ""
            except json.JSONDecodeError:
                detail = body
            hint = ""
            if exc.code == 404 and "not found" in detail.lower():
                hint = f"  Run `ollama list` to see installed tags; pull with `ollama pull {payload.get('model', '')}`."
            raise RuntimeError(
                f"Ollama {exc.code} on {self.host}/api/chat: "
                f"{detail or exc.reason}.{hint}"
            ) from exc
        except urllib.error.URLError as exc:
            # No response at all -- server unreachable.
            raise RuntimeError(
                f"Ollama request to {self.host}/api/chat failed: {exc}. "
                "Is `ollama serve` running? Set OLLAMA_HOST to point elsewhere."
            ) from exc

    def complete(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_event: OnEvent | None = None,
    ) -> TurnResult:
        emit = on_event or (lambda _e: None)
        emit({"kind": "turn_start", "model": self.name})

        wire_messages = [{"role": "system", "content": system_prompt}]
        wire_messages.extend(self._to_ollama_messages(messages))
        payload: dict[str, Any] = {
            "model": self.name,
            "messages": wire_messages,
            "tools": self._to_ollama_tools(tools),
            "stream": True,
            "think": self.think,
            "options": {"num_predict": self.max_output_tokens},
        }

        text_parts: list[str] = []
        final_tool_calls: list[dict[str, Any]] = []
        prompt_tokens = 0
        output_tokens = 0
        stop_reason = ""

        with self._post_stream(payload) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                msg = chunk.get("message") or {}
                delta = msg.get("content") or ""
                if delta:
                    text_parts.append(delta)
                    emit({"kind": "text", "delta": delta})
                # Models with a reasoning channel (qwen3, deepseek-r1, ...)
                # put their <think> chunks in a separate `thinking` field.
                # Surface them as `thinking` progress events so they're
                # visible (when enabled) rather than silently eating the
                # output-token budget.
                thinking = msg.get("thinking") or ""
                if thinking:
                    emit({"kind": "thinking", "delta": thinking})
                # Tool calls: Ollama emits them in the final chunk for most
                # models; a few stream partials. Keep the last non-empty set.
                if msg.get("tool_calls"):
                    final_tool_calls = msg["tool_calls"]
                if chunk.get("done"):
                    prompt_tokens = int(chunk.get("prompt_eval_count") or 0)
                    output_tokens = int(chunk.get("eval_count") or 0)
                    stop_reason = str(chunk.get("done_reason") or "")
                    break

        tool_calls: list[ToolCall] = []
        for tc in final_tool_calls:
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            # Ollama may return args as a dict OR as a JSON string, model-dependent.
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if not isinstance(args, dict):
                args = {}
            call_id = tc.get("id") or f"tc_{uuid.uuid4().hex[:8]}"
            name = fn.get("name") or ""
            emit({"kind": "tool_start", "id": call_id, "name": name})
            emit(
                {
                    "kind": "tool_args_delta",
                    "id": call_id,
                    "json": json.dumps(args),
                }
            )
            emit({"kind": "tool_end", "id": call_id})
            tool_calls.append(ToolCall(id=call_id, name=name, arguments=args))

        emit(
            {
                "kind": "turn_end",
                "stop_reason": stop_reason,
                "input_tokens": prompt_tokens,
                "output_tokens": output_tokens,
            }
        )
        return TurnResult(
            text="".join(text_parts),
            reasoning=None,
            tool_calls=tool_calls,
            input_tokens=prompt_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=0,
        )
