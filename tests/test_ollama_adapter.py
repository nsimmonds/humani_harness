from __future__ import annotations

import json
import unittest
from unittest import mock

from harness.adapters.base import OnEvent
from harness.adapters.ollama_adapter import OllamaAdapter


class _FakeResponse:
    """A context-manager HTTP response that iterates pre-canned NDJSON lines."""

    def __init__(self, lines: list[str]) -> None:
        self._lines = [l.encode("utf-8") + b"\n" for l in lines]

    def __enter__(self):
        return iter(self._lines)

    def __exit__(self, *_):
        return False


def _record_events(sink: list[dict]) -> OnEvent:
    def _emit(e: dict) -> None:
        sink.append(e)
    return _emit


class OllamaStreamTest(unittest.TestCase):
    def test_text_deltas_streamed_and_assembled(self) -> None:
        lines = [
            json.dumps({"message": {"content": "Hel"}, "done": False}),
            json.dumps({"message": {"content": "lo"}, "done": False}),
            json.dumps({"message": {"content": "", "role": "assistant"},
                        "done": True, "done_reason": "stop",
                        "prompt_eval_count": 42, "eval_count": 7}),
        ]
        a = OllamaAdapter()
        events: list[dict] = []
        with mock.patch.object(a, "_post_stream", return_value=_FakeResponse(lines)):
            result = a.complete("sys", [{"role": "user", "content": "hi"}], [],
                                on_event=_record_events(events))
        self.assertEqual(result.text, "Hello")
        self.assertEqual(result.tool_calls, [])
        self.assertEqual(result.input_tokens, 42)
        self.assertEqual(result.output_tokens, 7)
        # Live text deltas must reach the progress sink in order.
        text_deltas = [e["delta"] for e in events if e["kind"] == "text"]
        self.assertEqual(text_deltas, ["Hel", "lo"])
        self.assertEqual(events[0]["kind"], "turn_start")
        self.assertEqual(events[-1]["kind"], "turn_end")
        self.assertEqual(events[-1]["stop_reason"], "stop")

    def test_tool_call_dict_args_surface_as_toolcall(self) -> None:
        lines = [
            json.dumps({"message": {"content": ""}, "done": False}),
            json.dumps({
                "message": {
                    "content": "",
                    "tool_calls": [{"function": {
                        "name": "read_file",
                        "arguments": {"path": "x.py"},
                    }}],
                },
                "done": True, "done_reason": "tool_calls",
                "prompt_eval_count": 10, "eval_count": 3,
            }),
        ]
        a = OllamaAdapter()
        events: list[dict] = []
        with mock.patch.object(a, "_post_stream", return_value=_FakeResponse(lines)):
            result = a.complete("sys", [], [], on_event=_record_events(events))
        self.assertEqual(len(result.tool_calls), 1)
        tc = result.tool_calls[0]
        self.assertEqual(tc.name, "read_file")
        self.assertEqual(tc.arguments, {"path": "x.py"})
        # Even without an id from Ollama, we synthesize one so core_loop can
        # pair the tool_use with its tool_result on disk.
        self.assertTrue(tc.id)


if __name__ == "__main__":
    unittest.main()
