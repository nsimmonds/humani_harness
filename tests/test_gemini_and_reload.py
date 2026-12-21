from __future__ import annotations

import sys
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

    def test_gemini_retries_primary_after_fallback(self) -> None:
        calls: list[str] = []

        class _FlakyModels(_FakeModels):
            def generate_content(self, model, contents, config):
                calls.append(model)
                if model == "primary" and len(calls) == 1:
                    raise RuntimeError("503 UNAVAILABLE")
                return super().generate_content(model, contents, config)

        adapter = GeminiAdapter(
            model="primary",
            fallback_models=("backup",),
            retries_per_model=0,
            client=SimpleNamespace(models=_FlakyModels()),
        )
        msgs = [{"role": "user", "content": "hi"}]
        adapter.complete("sys", msgs, [])
        self.assertEqual(adapter.name, "backup")  # provenance reflects the serving model
        adapter.complete("sys", msgs, [])
        self.assertEqual(calls, ["primary", "backup", "primary"])
        self.assertEqual(adapter.name, "primary")

    def test_make_adapter_uses_reloaded_classes(self) -> None:
        import harness.adapters.mock_adapter as mock_mod
        import harness.reloader as reloader

        old_cls = mock_mod.MockAdapter
        reloader.reload_harness("harness")
        adapter = reloader.make_adapter("mock", "mock-x")
        self.assertIsNot(type(adapter), old_cls)
        self.assertIs(type(adapter), sys.modules["harness.adapters.mock_adapter"].MockAdapter)
        self.assertEqual(adapter.name, "mock-x")

    def test_transcript_store_keeps_session_id_on_resume(self) -> None:
        from harness.transcript import TranscriptStore

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.jsonl"
            first = TranscriptStore(path)
            first.append("turn", {"message": {"role": "user", "content": "hi"}})
            resumed = TranscriptStore(path)
            self.assertEqual(resumed.session_id, first.session_id)
            self.assertEqual(len(resumed.active_messages()), 1)
            self.assertNotEqual(TranscriptStore(Path(tmp) / "new.jsonl").session_id, first.session_id)


if __name__ == "__main__":
    unittest.main()
