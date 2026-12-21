from __future__ import annotations

import io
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

    def test_tool_call_string_json_args_are_parsed(self) -> None:
        # Some models emit `arguments` as a JSON string rather than an object.
        lines = [
            json.dumps({
                "message": {
                    "content": "",
                    "tool_calls": [{"function": {
                        "name": "run_command",
                        "arguments": '{"command": "ls"}',
                    }}],
                },
                "done": True, "prompt_eval_count": 0, "eval_count": 0,
            }),
        ]
        a = OllamaAdapter()
        with mock.patch.object(a, "_post_stream", return_value=_FakeResponse(lines)):
            result = a.complete("sys", [], [])
        self.assertEqual(result.tool_calls[0].arguments, {"command": "ls"})

    def test_message_conversion_tool_result_becomes_tool_role(self) -> None:
        # The on-disk transcript shape (tool-role messages with name +
        # content) must round-trip into Ollama's tool-result format without
        # a crash and preserve name and content.
        a = OllamaAdapter()
        wire = a._to_ollama_messages([
            {"role": "user", "content": "do it"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "t1", "name": "run_command", "arguments": {"command": "ls"}},
            ]},
            {"role": "tool", "tool_call_id": "t1", "name": "run_command",
             "content": "total 0", "is_error": False},
        ])
        self.assertEqual([m["role"] for m in wire], ["user", "assistant", "tool"])
        self.assertIn("tool_calls", wire[1])
        self.assertEqual(wire[2]["name"], "run_command")
        self.assertEqual(wire[2]["content"], "total 0")

    def test_bare_host_env_is_prefixed_with_scheme(self) -> None:
        # Ollama's CLI accepts bare "host:port". Make sure we don't try to
        # POST to "127.0.0.1:11434/api/chat" (which urllib treats as a path).
        with mock.patch.dict("os.environ", {"OLLAMA_HOST": "127.0.0.1:11434"}, clear=False):
            a = OllamaAdapter()
        self.assertEqual(a.host, "http://127.0.0.1:11434")

    def test_bearer_token_sets_authorization_header(self) -> None:
        # Capture the urllib Request the adapter builds; verify the
        # Authorization header reflects the token source (kwarg beats env,
        # env is used when kwarg is absent, no header when neither).
        import urllib.error

        captured: dict[str, dict] = {}

        def fake_urlopen(req, timeout=None):
            captured["headers"] = dict(req.headers)
            raise urllib.error.URLError("stop after header capture")

        cases = [
            # (adapter_kwargs, env, expected_header_or_None)
            ({"token": "explicit-abc"}, {}, "Bearer explicit-abc"),
            ({}, {"OLLAMA_TOKEN": "env-xyz"}, "Bearer env-xyz"),
            ({"token": "explicit-abc"}, {"OLLAMA_TOKEN": "env-xyz"},
             "Bearer explicit-abc"),  # explicit wins
            ({}, {}, None),
        ]
        for kwargs, env, expected in cases:
            captured.clear()
            with mock.patch.dict("os.environ", env, clear=False):
                if "OLLAMA_TOKEN" not in env:
                    os_env_patch = mock.patch.dict(
                        "os.environ", {"OLLAMA_TOKEN": ""}, clear=False
                    )
                    os_env_patch.start()
                try:
                    a = OllamaAdapter(**kwargs)
                finally:
                    if "OLLAMA_TOKEN" not in env:
                        os_env_patch.stop()
            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                with self.assertRaises(RuntimeError):
                    with a._post_stream({"model": a.name, "messages": [], "tools": []}):
                        pass
            # urllib normalizes header names (Authorization -> Authorization).
            got = captured["headers"].get("Authorization")
            self.assertEqual(got, expected, (kwargs, env))

    def test_connection_error_reports_host_and_hint(self) -> None:
        import urllib.error
        a = OllamaAdapter(host="http://nope.invalid:1")
        # Use urlopen directly so we exercise the real error-wrapping path.
        with mock.patch("urllib.request.urlopen",
                        side_effect=urllib.error.URLError("connection refused")):
            with self.assertRaises(RuntimeError) as cm:
                with a._post_stream({"model": a.name, "messages": [], "tools": []}):
                    pass
        self.assertIn("nope.invalid", str(cm.exception))
        self.assertIn("ollama serve", str(cm.exception))

    def test_thinking_field_is_emitted_as_thinking_event(self) -> None:
        """Qwen3 / DeepSeek-R1 surface <think> content in a separate
        `thinking` field. If we ignored it, the model could burn its whole
        output budget in silence and tool calls would never arrive."""
        lines = [
            json.dumps({"message": {"content": "", "thinking": "weighing..."}, "done": False}),
            json.dumps({"message": {"content": "done"}, "done": True,
                        "prompt_eval_count": 1, "eval_count": 1}),
        ]
        a = OllamaAdapter()
        events: list[dict] = []
        with mock.patch.object(a, "_post_stream", return_value=_FakeResponse(lines)):
            a.complete("sys", [], [], on_event=_record_events(events))
        thinking_deltas = [e["delta"] for e in events if e["kind"] == "thinking"]
        self.assertEqual(thinking_deltas, ["weighing..."])

    def test_think_flag_is_off_by_default_and_sent_in_payload(self) -> None:
        """Default is `think: false` so reasoning doesn't eat the output
        budget. Any explicit value (ctor arg or OLLAMA_THINK env) goes on
        the wire. We assert by capturing the payload the adapter posts."""
        captured: dict = {}

        def fake_post(payload):
            captured["payload"] = payload
            return _FakeResponse([json.dumps(
                {"message": {"content": "ok"}, "done": True,
                 "prompt_eval_count": 0, "eval_count": 0})])

        a = OllamaAdapter()
        with mock.patch.object(a, "_post_stream", side_effect=fake_post):
            a.complete("sys", [], [])
        self.assertIs(captured["payload"]["think"], False)

        captured.clear()
        a2 = OllamaAdapter(think=True)
        with mock.patch.object(a2, "_post_stream", side_effect=fake_post):
            a2.complete("sys", [], [])
        self.assertIs(captured["payload"]["think"], True)

        # Env opts in.
        captured.clear()
        with mock.patch.dict("os.environ", {"OLLAMA_THINK": "1"}, clear=False):
            a3 = OllamaAdapter()
        with mock.patch.object(a3, "_post_stream", side_effect=fake_post):
            a3.complete("sys", [], [])
        self.assertIs(captured["payload"]["think"], True)

    def test_404_model_not_found_surfaces_body_and_pull_hint(self) -> None:
        import urllib.error
        a = OllamaAdapter()
        body = json.dumps({"error": "model 'qwen3:8b' not found, try pulling it first"})
        http_err = urllib.error.HTTPError(
            url=f"{a.host}/api/chat", code=404, msg="Not Found",
            hdrs=None, fp=io.BytesIO(body.encode("utf-8")),
        )
        with mock.patch("urllib.request.urlopen", side_effect=http_err):
            with self.assertRaises(RuntimeError) as cm:
                with a._post_stream({"model": "qwen3:8b", "messages": [], "tools": []}):
                    pass
        text = str(cm.exception)
        self.assertIn("404", text)
        self.assertIn("qwen3:8b", text)
        self.assertIn("not found", text.lower())
        # The pull hint tells the user exactly how to fix it.
        self.assertIn("ollama pull qwen3:8b", text)


class OllamaWiringTest(unittest.TestCase):
    """The new backend must be reachable through the same seams every other
    backend is: make_adapter, DEFAULT_MODELS, and the /model validator."""

    def test_make_adapter_builds_ollama(self) -> None:
        from harness import reloader
        a = reloader.make_adapter("ollama", "qwen3:8b")
        self.assertEqual(a.provider, "ollama")
        self.assertEqual(a.name, "qwen3:8b")

    def test_default_model_registered(self) -> None:
        from harness.app import DEFAULT_MODELS
        self.assertIn("ollama", DEFAULT_MODELS)


if __name__ == "__main__":
    unittest.main()
