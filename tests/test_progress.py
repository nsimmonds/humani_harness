from __future__ import annotations

import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from harness.adapters.base import ToolCall, TurnResult
from harness.adapters.mock_adapter import MockAdapter
from harness.core_loop import HarnessLoop
from harness.progress import NullProgress, TextProgress, make_progress
from harness.rules_loader import RulesLoader
from harness.sandbox import CommandRunner
from harness.transcript import TranscriptStore


class MockEmitsSyntheticEvents(unittest.TestCase):
    def test_turn_start_text_tool_turn_end(self) -> None:
        captured: list[dict] = []
        adapter = MockAdapter(
            [
                TurnResult(
                    text="checking the file",
                    tool_calls=[ToolCall("c1", "read_file", {"path": "README.md"})],
                    input_tokens=42,
                    output_tokens=7,
                )
            ]
        )
        adapter.complete("sys", [], [], on_event=captured.append)

        kinds = [e["kind"] for e in captured]
        self.assertEqual(
            kinds,
            [
                "turn_start",
                "text",
                "tool_start",
                "tool_args_delta",
                "tool_end",
                "turn_end",
            ],
        )
        self.assertEqual(captured[0]["model"], adapter.name)
        self.assertEqual(captured[1]["delta"], "checking the file")
        self.assertEqual(captured[2]["name"], "read_file")
        self.assertEqual(captured[2]["id"], "c1")
        self.assertIn("README.md", captured[3]["json"])
        self.assertEqual(captured[5]["stop_reason"], "tool_use")
        self.assertEqual(captured[5]["input_tokens"], 42)

    def test_no_events_when_on_event_none(self) -> None:
        adapter = MockAdapter([TurnResult(text="hi")])
        # Must not raise and must not require a callback.
        result = adapter.complete("sys", [], [])
        self.assertEqual(result.text, "hi")


class CoreLoopPassesEventsThrough(unittest.TestCase):
    def test_on_event_fires_for_each_turn(self) -> None:
        captured: list[dict] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "hello.txt").write_text("hello\n", encoding="utf-8")
            store = TranscriptStore(root / "s.jsonl", session_id="prog")
            adapter = MockAdapter(
                [
                    TurnResult(
                        text="let me read it",
                        tool_calls=[ToolCall("c1", "read_file", {"path": "hello.txt"})],
                    ),
                    TurnResult(text="done"),
                ]
            )
            loop = HarnessLoop(
                repo_root=root,
                adapter=adapter,
                transcript=store,
                rules_loader=RulesLoader(root),
                runner=CommandRunner(root),
                on_event=captured.append,
            )
            self.assertEqual(loop.step("hi"), "done")

        # Two adapter turns => two turn_start / turn_end pairs.
        turn_starts = [e for e in captured if e["kind"] == "turn_start"]
        turn_ends = [e for e in captured if e["kind"] == "turn_end"]
        self.assertEqual(len(turn_starts), 2)
        self.assertEqual(len(turn_ends), 2)
        tool_starts = [e for e in captured if e["kind"] == "tool_start"]
        self.assertEqual([e["name"] for e in tool_starts], ["read_file"])

    def test_thinking_events_never_persisted(self) -> None:
        """Thinking deltas are display-only; the transcript must not see them."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = TranscriptStore(root / "s.jsonl", session_id="think")

            # Custom adapter that emits thinking events but the TurnResult has
            # no `reasoning` — matching the harness policy.
            class ThinkingMock(MockAdapter):
                def complete(self, system_prompt, messages, tools, on_event=None):
                    if on_event is not None:
                        on_event({"kind": "turn_start", "model": self.name})
                        on_event({"kind": "thinking", "delta": "secret reasoning"})
                        on_event({"kind": "text", "delta": "visible reply"})
                        on_event({"kind": "turn_end", "stop_reason": "end_turn",
                                  "input_tokens": 0, "output_tokens": 0})
                    return TurnResult(text="visible reply")

            captured: list[dict] = []
            loop = HarnessLoop(
                repo_root=root,
                adapter=ThinkingMock([]),
                transcript=store,
                rules_loader=RulesLoader(root),
                runner=CommandRunner(root),
                on_event=captured.append,
            )
            loop.step("hi")

        # The event stream saw thinking; the transcript did not.
        self.assertTrue(any(e["kind"] == "thinking" for e in captured))
        for ev in store.events():
            payload_text = str(ev.payload)
            self.assertNotIn("secret reasoning", payload_text)


class TextProgressRendering(unittest.TestCase):
    def _render(self, events: list[dict], **kwargs) -> str:
        buf = io.StringIO()
        prog = TextProgress(stream=buf, color=False, **kwargs)
        for ev in events:
            prog(ev)
        return buf.getvalue()

    def test_text_delta_streams_inline(self) -> None:
        out = self._render(
            [
                {"kind": "turn_start", "model": "m"},
                {"kind": "text", "delta": "Hello "},
                {"kind": "text", "delta": "world."},
                {"kind": "turn_end", "stop_reason": "end_turn",
                 "input_tokens": 0, "output_tokens": 0},
            ]
        )
        self.assertIn("Hello world.", out)

    def test_tool_line_prints_after_args_parse(self) -> None:
        out = self._render(
            [
                {"kind": "turn_start", "model": "m"},
                {"kind": "tool_start", "id": "t1", "name": "read_file"},
                {"kind": "tool_args_delta", "id": "t1", "json": '{"path":'},
                # Before the args parse, nothing should have been printed yet
                # beyond possible turn_start. After the next chunk, args parse.
                {"kind": "tool_args_delta", "id": "t1", "json": '"README.md"}'},
                {"kind": "tool_end", "id": "t1"},
                {"kind": "turn_end", "stop_reason": "tool_use",
                 "input_tokens": 0, "output_tokens": 0},
            ]
        )
        self.assertIn("read_file", out)
        self.assertIn('"README.md"', out)
        # No partial JSON leaked:
        self.assertNotIn("{\"path\":\n", out)

    def test_tool_line_prints_at_end_even_if_args_never_parse(self) -> None:
        out = self._render(
            [
                {"kind": "turn_start", "model": "m"},
                {"kind": "tool_start", "id": "t1", "name": "run_command"},
                # No args_delta at all — common for Gemini when args are empty.
                {"kind": "tool_end", "id": "t1"},
            ]
        )
        self.assertIn("run_command", out)

    def test_tool_line_uses_dot_marker(self) -> None:
        """Each tool call should produce one `⏺ name(args)` line."""
        out = self._render(
            [
                {"kind": "tool_start", "id": "t1", "name": "read_file"},
                {"kind": "tool_args_delta", "id": "t1", "json": '{"path": "x.py"}'},
                {"kind": "tool_end", "id": "t1"},
            ]
        )
        # Exactly one marker, on its own line, followed by the tool call.
        self.assertEqual(out.count("⏺"), 1)
        self.assertIn('⏺ read_file(path="x.py")', out)

    def test_tool_line_is_colored_when_color_on(self) -> None:
        buf = io.StringIO()
        prog = TextProgress(stream=buf, color=True)
        prog({"kind": "tool_start", "id": "t1", "name": "read_file"})
        prog({"kind": "tool_args_delta", "id": "t1", "json": '{"path": "x"}'})
        prog({"kind": "tool_end", "id": "t1"})
        out = buf.getvalue()
        # ANSI cyan around the marker and tool name.
        self.assertIn("\x1b[36m⏺\x1b[0m", out)
        self.assertIn("\x1b[36mread_file\x1b[0m", out)

    def test_thinking_can_be_hidden(self) -> None:
        shown = self._render(
            [
                {"kind": "thinking", "delta": "weighing options"},
            ],
            show_thinking=True,
        )
        hidden = self._render(
            [
                {"kind": "thinking", "delta": "weighing options"},
            ],
            show_thinking=False,
        )
        self.assertIn("weighing options", shown)
        self.assertNotIn("weighing options", hidden)


class ScratchpadFiltering(unittest.TestCase):
    def _render(self, events: list[dict], **kwargs) -> str:
        buf = io.StringIO()
        prog = TextProgress(stream=buf, color=False, **kwargs)
        for ev in events:
            prog(ev)
        return buf.getvalue()

    def test_scratchpad_collapsed_hides_content(self) -> None:
        out = self._render(
            [
                {"kind": "turn_start", "model": "m"},
                {"kind": "text", "delta": "Before. <scratchpad>secret plan</scratchpad> After."},
                {"kind": "turn_end", "stop_reason": "end_turn",
                 "input_tokens": 0, "output_tokens": 0},
            ]
        )
        self.assertIn("Before.", out)
        self.assertIn("After.", out)
        self.assertIn("thinking", out)
        self.assertNotIn("secret plan", out)

    def test_scratchpad_reveal_streams_content(self) -> None:
        out = self._render(
            [
                {"kind": "turn_start", "model": "m"},
                {"kind": "text", "delta": "Before. <scratchpad>secret plan</scratchpad> After."},
                {"kind": "turn_end", "stop_reason": "end_turn",
                 "input_tokens": 0, "output_tokens": 0},
            ],
            reveal_scratch=True,
        )
        self.assertIn("Before.", out)
        self.assertIn("After.", out)
        self.assertIn("secret plan", out)
        # No spinner when revealed from the start.
        self.assertNotIn("thinking", out)

    def test_scratchpad_tag_split_across_deltas(self) -> None:
        """Partial `<scratchpad>` straddling a delta boundary must still be
        detected — not emitted as literal text."""
        out = self._render(
            [
                {"kind": "turn_start", "model": "m"},
                {"kind": "text", "delta": "Before. <scra"},
                {"kind": "text", "delta": "tchpad>plan</scratch"},
                {"kind": "text", "delta": "pad> After."},
                {"kind": "turn_end", "stop_reason": "end_turn",
                 "input_tokens": 0, "output_tokens": 0},
            ]
        )
        self.assertIn("Before.", out)
        self.assertIn("After.", out)
        self.assertNotIn("<scratchpad>", out)
        self.assertNotIn("</scratchpad>", out)
        self.assertNotIn("plan", out)

    def test_spinner_advances_frames(self) -> None:
        """Each scratchpad text delta should advance the spinner character."""
        buf = io.StringIO()
        prog = TextProgress(stream=buf, color=False)
        prog({"kind": "turn_start", "model": "m"})
        prog({"kind": "text", "delta": "<scratchpad>"})      # enter → frame |
        prog({"kind": "text", "delta": "aaa"})               # advance → /
        prog({"kind": "text", "delta": "bbb"})               # advance → -
        prog({"kind": "text", "delta": "ccc"})               # advance → \
        prog({"kind": "text", "delta": "</scratchpad>"})     # exit, clears
        prog({"kind": "turn_end", "stop_reason": "end_turn",
              "input_tokens": 0, "output_tokens": 0})
        out = buf.getvalue()
        # All four classic spinner frames should have appeared.
        for frame in ("|", "/", "-", "\\"):
            self.assertIn(f"{frame} thinking", out)

    def test_spinner_line_cleared_after_scratchpad(self) -> None:
        """After the close tag, the spinner line is overwritten with blanks +
        CR so subsequent text starts on a clean line."""
        out = self._render(
            [
                {"kind": "turn_start", "model": "m"},
                {"kind": "text", "delta": "<scratchpad>x</scratchpad>reply"},
                {"kind": "turn_end", "stop_reason": "end_turn",
                 "input_tokens": 0, "output_tokens": 0},
            ]
        )
        # The clear sequence ("\r" + spaces + "\r") must precede "reply".
        self.assertIn("\r", out)
        self.assertIn("reply", out)
        self.assertNotIn("thinking…reply", out)

    def test_toggle_reveal_scratch_flips_flag_silently(self) -> None:
        """Toggle only mutates the flag — user-facing ack is the REPL's job."""
        buf = io.StringIO()
        prog = TextProgress(stream=buf, color=False)
        self.assertFalse(prog.reveal_scratch)
        prog.toggle_reveal_scratch()
        self.assertTrue(prog.reveal_scratch)
        prog.toggle_reveal_scratch()
        self.assertFalse(prog.reveal_scratch)
        # No output: toggling is pure state mutation.
        self.assertEqual(buf.getvalue(), "")

    def test_announce_clears_active_spinner_and_writes_dimmed(self) -> None:
        """announce() must not crash if called mid-stream, must clear a live
        spinner, and must produce a visible line."""
        buf = io.StringIO()
        prog = TextProgress(stream=buf, color=False)
        # Prime the spinner by streaming into a scratchpad.
        prog({"kind": "turn_start", "model": "m"})
        prog({"kind": "text", "delta": "<scratchpad>hmm"})
        self.assertTrue(prog._spinner_active)
        prog.announce("[scratchpad revealed]")
        self.assertFalse(prog._spinner_active)
        self.assertIn("[scratchpad revealed]", buf.getvalue())

    def test_announce_without_active_spinner_still_writes(self) -> None:
        buf = io.StringIO()
        prog = TextProgress(stream=buf, color=False)
        prog.announce("[hello]")
        self.assertIn("[hello]", buf.getvalue())

    def test_env_var_enables_reveal_at_construction(self) -> None:
        with mock.patch.dict(os.environ, {"HUMANI_REVEAL_SCRATCH": "1"}):
            prog = make_progress("text", stream=io.StringIO(), color=False)
        self.assertTrue(getattr(prog, "reveal_scratch", False))

    def test_turn_start_resets_scratchpad_state(self) -> None:
        """A dangling open scratchpad from a prior turn must not leak across."""
        buf = io.StringIO()
        prog = TextProgress(stream=buf, color=False)
        prog({"kind": "turn_start", "model": "m"})
        prog({"kind": "text", "delta": "<scratchpad>oops"})  # no close tag
        prog({"kind": "turn_end", "stop_reason": "end_turn",
              "input_tokens": 0, "output_tokens": 0})
        # Next turn: plain text with no scratchpad tags.
        buf.truncate(0); buf.seek(0)
        prog({"kind": "turn_start", "model": "m"})
        prog({"kind": "text", "delta": "fresh reply"})
        prog({"kind": "turn_end", "stop_reason": "end_turn",
              "input_tokens": 0, "output_tokens": 0})
        self.assertIn("fresh reply", buf.getvalue())
        # It should render as normal text, not as scratchpad content.
        self.assertNotIn("thinking", buf.getvalue())

    def test_scratchpad_before_tool_call_leaves_clean_line(self) -> None:
        """Spinner cleared before a tool-call line is printed."""
        out = self._render(
            [
                {"kind": "turn_start", "model": "m"},
                {"kind": "text", "delta": "<scratchpad>thinking..."},  # unterminated
                {"kind": "tool_start", "id": "t1", "name": "read_file"},
                {"kind": "tool_args_delta", "id": "t1", "json": '{"path":"x"}'},
                {"kind": "tool_end", "id": "t1"},
                {"kind": "turn_end", "stop_reason": "tool_use",
                 "input_tokens": 0, "output_tokens": 0},
            ]
        )
        # The tool line is present and not concatenated with the spinner.
        self.assertIn("⏺ read_file", out)
        # The spinner's trailing "thinking…" must be cleared before ⏺.
        # (i.e. there's a \r+spaces+\r between them)
        tool_idx = out.index("⏺")
        self.assertIn("\r", out[:tool_idx])


class MakeProgressFactory(unittest.TestCase):
    # These assertions compare class names rather than identities because
    # another test file calls reload_harness("harness"), which rebinds the
    # module's class objects.
    def test_none_mode_returns_null(self) -> None:
        self.assertEqual(type(make_progress("none")).__name__, "NullProgress")

    def test_auto_returns_null_on_non_tty(self) -> None:
        stream = io.StringIO()  # no isatty attribute returning True
        prog = make_progress("auto", stream=stream)
        self.assertEqual(type(prog).__name__, "NullProgress")

    def test_text_mode_forces_textprogress_even_on_non_tty(self) -> None:
        stream = io.StringIO()
        prog = make_progress("text", stream=stream, color=False)
        self.assertEqual(type(prog).__name__, "TextProgress")
        prog({"kind": "text", "delta": "x"})
        self.assertEqual(stream.getvalue(), "x")

    def test_env_var_overrides_default(self) -> None:
        with mock.patch.dict(os.environ, {"HUMANI_PROGRESS": "none"}):
            self.assertEqual(type(make_progress()).__name__, "NullProgress")


if __name__ == "__main__":
    unittest.main()
