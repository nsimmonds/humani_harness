"""Vercel AI Gateway via its OpenAI-compatible Chat Completions endpoint."""
from __future__ import annotations

import json
import os
from typing import Any

from .base import OnEvent, ToolCall, TurnResult


class VercelAdapter:
    supports_images = True
    provider = "vercel"
    context_limit = 128_000
    compact_at_ratio = 0.75

    def should_compact(self, messages: list[dict[str, Any]], last_input_tokens: int) -> bool:
        return last_input_tokens >= int(self.context_limit * self.compact_at_ratio)

    def __init__(self, model: str, *, client: Any | None = None) -> None:
        self.name = model
        if client is None:
            from openai import OpenAI

            key = os.environ.get("VERCEL_AI_GATEWAY_API_KEY")
            if not key:
                raise RuntimeError("Set VERCEL_AI_GATEWAY_API_KEY to use the Vercel AI Gateway backend")
            client = OpenAI(api_key=key, base_url="https://ai-gateway.vercel.sh/v1", timeout=120.0)
        self.client = client

    def compact(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        start = max(0, len(messages) - 8)
        # Don't start in the middle of an assistant/tool exchange.
        while start < len(messages) and messages[start]["role"] == "tool":
            start -= 1
            if start <= 0:
                return messages
        if not start:
            return messages
        return [{"role": "user", "content": f"[Compacted {start} earlier messages.]"}, *messages[start:]]

    def _configure_request(self, request: dict[str, Any]) -> None:
        """Allow a compatible provider to set request-specific options."""

    def complete(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_event: OnEvent | None = None,
    ) -> TurnResult:
        wire: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for message in messages:
            role = message["role"]
            entry = {"role": role, "content": message.get("content", "")}
            if role == "user" and (image := message.get("image")):
                entry["content"] = [
                    {"type": "text", "text": entry["content"]},
                    {"type": "image_url", "image_url": {"url": image.data_url}},
                ]
            elif role == "assistant" and message.get("tool_calls"):
                entry["tool_calls"] = [
                    {
                        "type": "function",
                        "id": call["id"],
                        "function": {
                            "name": call["name"],
                            "arguments": json.dumps(call["arguments"]),
                        },
                    }
                    for call in message["tool_calls"]
                ]
            elif role == "tool":
                entry["tool_call_id"] = message["tool_call_id"]
            wire.append(entry)

        request: dict[str, Any] = {"model": self.name, "messages": wire, "stream": False}
        if tools:
            request["tools"] = [{"type": "function", "function": tool} for tool in tools]
        self._configure_request(request)
        if on_event:
            on_event({"kind": "turn_start", "model": self.name})
        response = self.client.chat.completions.create(**request)
        if not response.choices:
            raise RuntimeError(f"{self.provider} returned no choices")
        choice = response.choices[0]
        message = choice.message
        result = TurnResult(
            text=message.content or "",
            tool_calls=[
                ToolCall(call.id, call.function.name, json.loads(call.function.arguments))
                for call in (message.tool_calls or [])
            ],
            input_tokens=getattr(response.usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(response.usage, "completion_tokens", 0) or 0,
        )
        if on_event:
            if result.text:
                on_event({"kind": "text", "delta": result.text})
            on_event({
                "kind": "turn_end",
                "stop_reason": choice.finish_reason,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
            })
        return result
