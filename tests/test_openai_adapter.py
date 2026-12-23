from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest import mock

from harness.adapters.base import OnEvent, ToolCall
from harness.adapters.openai_adapter import OpenAIAdapter


# ---- fake SDK objects -----------------------------------------------------
#
# The OpenAI SDK returns pydantic-ish models for .output items. The adapter
# only touches `.type`, `.id`, `.call_id`, `.name`, `.arguments`, `.content`,
# `.text`, `.summary`, and `.model_dump()`. We mirror that with plain
# namespaces plus a `model_dump` closure for reasoning items (which must
# round-trip verbatim).


def _ns(**kwargs):
    return SimpleNamespace(**kwargs)


def _reasoning_item(enc: str, summary_text: str | None = None):
    dump = {"type": "reasoning", "encrypted_content": enc}
    if summary_text:
        dump["summary"] = [{"type": "summary_text", "text": summary_text}]
    item = _ns(
        type="reasoning",
        encrypted_content=enc,
        summary=[_ns(type="summary_text", text=summary_text)] if summary_text else [],
    )
    item.model_dump = lambda exclude_none=True: dict(dump)
    return item


def _message_item(text: str):
    return _ns(
        type="message",
        content=[_ns(type="output_text", text=text)],
    )


def _function_call_item(call_id: str, name: str, args: dict):
    return _ns(
        type="function_call",
        id=f"item_{call_id}",
        call_id=call_id,
        name=name,
        arguments=json.dumps(args),
    )


def _fake_response(output, *, input_tokens=0, output_tokens=0, status="completed"):
    return _ns(
        output=output,
        usage=_ns(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            input_tokens_details=_ns(cached_tokens=0),
        ),
        status=status,
    )


def _record(sink: list[dict]) -> OnEvent:
    def _emit(e: dict) -> None:
        sink.append(e)
    return _emit


# ---- basic completion -----------------------------------------------------


class OpenAIBasicTest(unittest.TestCase):
    def _adapter_with_fake_responses(self, response):
        client = _ns(responses=_ns(create=mock.Mock(return_value=response)))
        # No `stream` attr -> adapter takes the non-streaming path.
        return OpenAIAdapter(client=client), client

    def test_text_only_response_returns_text_and_usage(self) -> None:
        resp = _fake_response([_message_item("Hello world")], input_tokens=12, output_tokens=3)
        a, client = self._adapter_with_fake_responses(resp)
        events: list[dict] = []
        result = a.complete("sys", [{"role": "user", "content": "hi"}], [], on_event=_record(events))
        self.assertEqual(result.text, "Hello world")
        self.assertEqual(result.tool_calls, [])
        self.assertEqual(result.input_tokens, 12)
        self.assertEqual(result.output_tokens, 3)
        client.responses.create.assert_called_once()

    def test_function_call_output_item_becomes_toolcall(self) -> None:
        resp = _fake_response([_function_call_item("call_1", "read_file", {"path": "x.py"})])
        a, _ = self._adapter_with_fake_responses(resp)
        result = a.complete("sys", [], [], on_event=_record([]))
        self.assertEqual(len(result.tool_calls), 1)
        self.assertEqual(result.tool_calls[0].name, "read_file")
        self.assertEqual(result.tool_calls[0].arguments, {"path": "x.py"})
        self.assertEqual(result.tool_calls[0].id, "call_1")


# ---- wire conversion ------------------------------------------------------


class OpenAIWireConversionTest(unittest.TestCase):
    def test_tool_result_round_trips_as_function_call_output(self) -> None:
        a = OpenAIAdapter(client=_ns(responses=_ns()))
        items = a._to_openai_input([
            {"role": "user", "content": "do it"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "name": "run_command", "arguments": {"command": "ls"}},
            ]},
            {"role": "tool", "tool_call_id": "call_1", "name": "run_command",
             "content": "total 0", "is_error": False},
        ])
        types = [it["type"] for it in items]
        self.assertEqual(types, ["message", "function_call", "function_call_output"])
        self.assertEqual(items[1]["call_id"], "call_1")
        self.assertEqual(items[1]["arguments"], json.dumps({"command": "ls"}))
        self.assertEqual(items[2]["call_id"], "call_1")
        self.assertEqual(items[2]["output"], "total 0")

    def test_assistant_text_and_tool_calls_produce_separate_items(self) -> None:
        a = OpenAIAdapter(client=_ns(responses=_ns()))
        items = a._to_openai_input([
            {"role": "assistant", "content": "thinking out loud", "tool_calls": [
                {"id": "c1", "name": "read_file", "arguments": {"path": "a"}},
            ]},
        ])
        self.assertEqual([it["type"] for it in items], ["message", "function_call"])
        self.assertEqual(items[0]["content"][0]["text"], "thinking out loud")


# ---- encrypted reasoning round-trip ---------------------------------------


class OpenAIReasoningRoundTripTest(unittest.TestCase):
    """The adapter's core correctness guarantee for reasoning models: the
    encrypted reasoning item emitted on turn N must appear immediately
    before the matching function_call when we send turn N+1. If we lose
    or misplace it, the API drops reasoning continuity across tool calls."""

    def test_reasoning_blob_is_spliced_before_matching_function_call(self) -> None:
        # Turn 1 of a reasoning model: reasoning item, then a function_call.
        resp = _fake_response([
            _reasoning_item("ENC-ABC", summary_text="plan"),
            _function_call_item("call_1", "read_file", {"path": "x"}),
        ])
        client = _ns(responses=_ns(create=mock.Mock(return_value=resp)))
        a = OpenAIAdapter(client=client)
        a.complete("sys", [{"role": "user", "content": "hi"}], [])

        # Turn 2 input must splice reasoning directly before the function_call
        # that matched call_1.
        items = a._to_openai_input([
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "name": "read_file", "arguments": {"path": "x"}},
            ]},
            {"role": "tool", "tool_call_id": "call_1", "name": "read_file",
             "content": "contents", "is_error": False},
        ])
        types = [it["type"] for it in items]
        self.assertEqual(types, ["reasoning", "function_call", "function_call_output"])
        self.assertEqual(items[0]["encrypted_content"], "ENC-ABC")
        # And the cache is cleared -- reasoning items are single-use.
        self.assertEqual(a._reasoning_by_tool_id, {})

    def test_reasoning_summary_surfaces_as_thinking_event(self) -> None:
        resp = _fake_response([
            _reasoning_item("ENC", summary_text="deciding between A and B"),
            _message_item("picked A"),
        ])
        client = _ns(responses=_ns(create=mock.Mock(return_value=resp)))
        a = OpenAIAdapter(client=client)
        events: list[dict] = []
        a.complete("sys", [], [], on_event=_record(events))
        thinking = [e["delta"] for e in events if e["kind"] == "thinking"]
        self.assertEqual(thinking, ["deciding between A and B"])

    def test_trailing_reasoning_without_tool_call_attaches_to_next_assistant_turn(self) -> None:
        # Text-only reasoning turn: reasoning item is held as trailing,
        # replayed at the end of the next assistant turn's items.
        resp = _fake_response([
            _reasoning_item("ENC-TRAIL"),
            _message_item("answer"),
        ])
        client = _ns(responses=_ns(create=mock.Mock(return_value=resp)))
        a = OpenAIAdapter(client=client)
        a.complete("sys", [], [])
        self.assertEqual(len(a._trailing_reasoning), 1)

        items = a._to_openai_input([
            {"role": "assistant", "content": "answer", "tool_calls": []},
        ])
        # message first, then trailing reasoning appended.
        self.assertEqual([it["type"] for it in items], ["message", "reasoning"])
        self.assertEqual(a._trailing_reasoning, [])

    def test_compaction_clears_cached_reasoning(self) -> None:
        # A reasoning blob keyed to a tool_use id that's about to be
        # compacted away would never find its anchor. Compact must drop it.
        resp = _fake_response([
            _reasoning_item("ENC"),
            _function_call_item("call_1", "read_file", {"path": "x"}),
        ])
        client = _ns(responses=_ns(create=mock.Mock(return_value=resp)))
        a = OpenAIAdapter(client=client)
        a.complete("sys", [], [])
        self.assertIn("call_1", a._reasoning_by_tool_id)
        a.compact([{"role": "user", "content": "x"}])
        self.assertEqual(a._reasoning_by_tool_id, {})
        self.assertEqual(a._trailing_reasoning, [])


# ---- request shape --------------------------------------------------------


class OpenAIRequestShapeTest(unittest.TestCase):
    def _capture_create_kwargs(self):
        captured: dict = {}

        def _create(**kwargs):
            captured["kwargs"] = kwargs
            return _fake_response([_message_item("ok")])

        client = _ns(responses=_ns(create=_create))
        return OpenAIAdapter(client=client), captured

    def test_includes_encrypted_reasoning_and_disables_store(self) -> None:
        a, captured = self._capture_create_kwargs()
        a.complete("sys", [{"role": "user", "content": "hi"}], [])
        kw = captured["kwargs"]
        self.assertIn("reasoning.encrypted_content", kw["include"])
        # `store=False` keeps conversations off OpenAI's server-side store;
        # harness owns the transcript on disk.
        self.assertIs(kw["store"], False)
        self.assertEqual(kw["instructions"], "sys")

    def test_reasoning_can_be_disabled_by_env(self) -> None:
        a, captured = self._capture_create_kwargs()
        with mock.patch.dict("os.environ", {"HUMANI_OPENAI_REASONING": "0"}, clear=False):
            a.complete("sys", [], [])
        self.assertNotIn("reasoning", captured["kwargs"])

    def test_effort_env_is_respected(self) -> None:
        with mock.patch.dict("os.environ", {"HUMANI_OPENAI_EFFORT": "high"}, clear=False):
            a, captured = self._capture_create_kwargs()
        a.complete("sys", [], [])
        self.assertEqual(captured["kwargs"]["reasoning"]["effort"], "high")

    def test_tools_are_converted_to_responses_api_shape(self) -> None:
        a, captured = self._capture_create_kwargs()
        a.complete("sys", [], [{
            "name": "read_file",
            "description": "read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        }])
        tools = captured["kwargs"]["tools"]
        self.assertEqual(tools[0]["type"], "function")
        self.assertEqual(tools[0]["name"], "read_file")
        self.assertIn("parameters", tools[0])


# ---- streaming path -------------------------------------------------------


class _FakeStream:
    """Context-manager stream yielding SDK-style typed events."""

    def __init__(self, events, final):
        self._events = events
        self._final = final

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def __iter__(self):
        return iter(self._events)

    def get_final_response(self):
        return self._final


class OpenAIStreamingTest(unittest.TestCase):
    def test_text_deltas_and_tool_args_reach_progress_sink(self) -> None:
        # Item added: function_call with item_id + call_id so the adapter
        # can bridge subsequent arg-delta events (keyed by item_id) back to
        # the tool-call id the harness uses.
        item_id = "item_1"
        call_id = "call_abc"
        fc_item = _ns(type="function_call", id=item_id, call_id=call_id, name="read_file")

        events = [
            _ns(type="response.output_text.delta", delta="Hel"),
            _ns(type="response.output_text.delta", delta="lo"),
            _ns(type="response.output_item.added", item=fc_item),
            _ns(type="response.function_call_arguments.delta", item_id=item_id, delta='{"path":'),
            _ns(type="response.function_call_arguments.delta", item_id=item_id, delta='"x"}'),
            _ns(type="response.output_item.done", item=fc_item),
            _ns(type="response.reasoning_summary_text.delta", delta="plan A"),
        ]
        final = _fake_response(
            [_message_item("Hello"), _function_call_item(call_id, "read_file", {"path": "x"})],
            input_tokens=5, output_tokens=2,
        )
        stream = _FakeStream(events, final)
        client = _ns(responses=_ns(stream=mock.Mock(return_value=stream), create=mock.Mock()))
        a = OpenAIAdapter(client=client)

        sink: list[dict] = []
        result = a.complete("sys", [], [], on_event=_record(sink))

        # Ordered text deltas.
        self.assertEqual(
            [e["delta"] for e in sink if e["kind"] == "text"],
            ["Hel", "lo"],
        )
        # Tool-start carries the call_id (not the item_id), so the loop can
        # pair it with the tool_result on disk.
        starts = [e for e in sink if e["kind"] == "tool_start"]
        self.assertEqual(starts[0]["id"], call_id)
        self.assertEqual(starts[0]["name"], "read_file")
        # Tool-args-delta events are keyed by call_id too.
        arg_deltas = [e for e in sink if e["kind"] == "tool_args_delta"]
        self.assertEqual("".join(e["json"] for e in arg_deltas), '{"path":"x"}')
        self.assertTrue(all(e["id"] == call_id for e in arg_deltas))
        # Reasoning summary deltas surface as thinking events.
        self.assertEqual(
            [e["delta"] for e in sink if e["kind"] == "thinking"],
            ["plan A"],
        )
        # Final usage pulled from `get_final_response`.
        self.assertEqual(result.input_tokens, 5)
        self.assertEqual(result.output_tokens, 2)
        self.assertEqual(sink[-1]["kind"], "turn_end")

    def test_stream_disabled_by_env_uses_create(self) -> None:
        stream_mock = mock.Mock()
        create_mock = mock.Mock(return_value=_fake_response([_message_item("ok")]))
        client = _ns(responses=_ns(stream=stream_mock, create=create_mock))
        a = OpenAIAdapter(client=client)
        with mock.patch.dict("os.environ", {"HUMANI_STREAM": "0"}, clear=False):
            a.complete("sys", [], [])
        create_mock.assert_called_once()
        stream_mock.assert_not_called()


# ---- wiring ---------------------------------------------------------------


class OpenAIWiringTest(unittest.TestCase):
    """Same seams every other backend uses: make_adapter, DEFAULT_MODELS,
    pip-package hint, and the /model validator."""

    def test_make_adapter_builds_openai(self) -> None:
        from harness import reloader
        # Patch the SDK import inside the adapter module so we don't need
        # `openai` installed to exercise the wiring path.
        fake_openai = _ns(OpenAI=lambda **kw: _ns(responses=_ns()))
        with mock.patch.dict("sys.modules", {"openai": fake_openai}):
            a = reloader.make_adapter("openai", "gpt-5")
        self.assertEqual(a.provider, "openai")
        self.assertEqual(a.name, "gpt-5")

    def test_default_model_registered(self) -> None:
        from harness.app import DEFAULT_MODELS
        self.assertIn("openai", DEFAULT_MODELS)

    def test_pip_hint_for_missing_sdk(self) -> None:
        # If the SDK is missing, the raw ImportError should be converted to
        # a RuntimeError naming the pip package to install.
        from harness import reloader

        def _raise_import(*_a, **_k):
            raise ImportError("No module named 'openai'")

        with mock.patch.dict("sys.modules", {"openai": None}), \
             mock.patch("harness.adapters.openai_adapter.OpenAIAdapter.__init__",
                        side_effect=_raise_import):
            with self.assertRaises(RuntimeError) as cm:
                reloader.make_adapter("openai", "gpt-5")
        self.assertIn("openai", str(cm.exception))
        self.assertIn("pip install", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
