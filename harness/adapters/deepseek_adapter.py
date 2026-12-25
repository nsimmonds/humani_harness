"""Direct DeepSeek API via OpenAI-compatible Chat Completions."""
from __future__ import annotations

import os
from typing import Any

from .vercel_adapter import VercelAdapter


class DeepSeekAdapter(VercelAdapter):
    provider = "deepseek"
    supports_images = False

    def __init__(self, model: str, *, client: Any | None = None) -> None:
        if client is None:
            key = os.environ.get("DEEPSEEK_API_KEY")
            if not key:
                raise RuntimeError("Set DEEPSEEK_API_KEY to use the DeepSeek backend")
            from openai import OpenAI

            client = OpenAI(api_key=key, base_url="https://api.deepseek.com", timeout=120.0)
        super().__init__(model, client=client)

    def _configure_request(self, request: dict[str, Any]) -> None:
        # DeepSeek thinking-mode tool calls require replaying reasoning content.
        request["extra_body"] = {"thinking": {"type": "disabled"}}
