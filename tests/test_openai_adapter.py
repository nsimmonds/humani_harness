from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest import mock

from harness.adapters.base import OnEvent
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


if __name__ == "__main__":
    unittest.main()
