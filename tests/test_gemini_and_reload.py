from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from harness.adapters.gemini_adapter import GeminiAdapter
from harness.reloader import reload_harness


class _FakeModels:
    def generate_content(self, model, contents, config):
        fc = SimpleNamespace(id="g1", name="read_file", args={"path": "README.md"})
        thought_part = SimpleNamespace(thought=True, text="hidden thought", function_call=None)
        text_part = SimpleNamespace(thought=False, text="<scratchpad>check README</scratchpad>", function_call=None)
        fc_part = SimpleNamespace(thought=False, text=None, function_call=fc)
        return SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(parts=[thought_part, text_part, fc_part]))],
            usage_metadata=SimpleNamespace(
                prompt_token_count=42,
                candidates_token_count=12,
                cached_content_token_count=0,
            ),
        )


class GeminiAndReloadTest(unittest.TestCase):
    def test_gemini_adapter_drops_thought_parts_and_parses_tool_calls(self) -> None:
        fake_client = SimpleNamespace(models=_FakeModels())
        adapter = GeminiAdapter(client=fake_client)
        res = adapter.complete(
            "sys",
            [{"role": "user", "content": "hi"}],
            [{"name": "read_file", "description": "read", "parameters": {"type": "object"}}],
        )
        self.assertEqual(res.text, "<scratchpad>check README</scratchpad>")
        self.assertIsNone(res.reasoning)
        self.assertEqual(len(res.tool_calls), 1)
        self.assertEqual(res.tool_calls[0].name, "read_file")
        self.assertEqual(res.input_tokens, 42)

    def test_reload_harness_returns_loaded_modules(self) -> None:
        reloaded = reload_harness("harness")
        self.assertIn("harness.core_loop", reloaded)
        self.assertIn("harness.adapters.gemini_adapter", reloaded)


if __name__ == "__main__":
    unittest.main()
