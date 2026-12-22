from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from harness import summarize as sm
from harness.transcript import TranscriptStore


def _assistant_event(store: TranscriptStore, content: str):
    """Append and return an assistant turn carrying `content`."""
    return store.append(
        "turn",
        {"message": {"role": "assistant", "content": content}},
        provider="ollama", model="qwen3:8b",
    )


class SummarizerTest(unittest.TestCase):
    def test_summary_above_threshold_writes_ok_event_and_substitutes(self) -> None:
        """End-to-end: summarizer runs, writes an event, and the next
        active_messages() replaces the block with the summary text."""
        with tempfile.TemporaryDirectory() as tmp:
            store = TranscriptStore(Path(tmp) / "s.jsonl", session_id="e")
            long_body = "x" * 2000
            ev = _assistant_event(store, f"pre <scratchpad>{long_body}</scratchpad> post")

            with mock.patch.object(sm, "_request_summary", return_value=("ok", "picked a plan.")):
                sm.summarize_assistant_turn(
                    store, ev.event_id,
                    ev.payload["message"]["content"],
                    current_backend="ollama", current_model="qwen3:8b",
                )

            summary_evs = [e for e in store.events() if e.kind == "scratchpad_summary"]
            self.assertEqual(len(summary_evs), 1)
            self.assertEqual(summary_evs[0].payload["status"], "ok")
            self.assertEqual(summary_evs[0].payload["summary"], "picked a plan.")

            # And active_messages substitutes it.
            msg = next(m for m in store.active_messages() if m.get("role") == "assistant")
            self.assertIn("[scratchpad summary: picked a plan.]", msg["content"])
            self.assertNotIn("xxxxx", msg["content"])

    def test_small_scratchpad_is_skipped_and_falls_back_to_char_count(self) -> None:
        """Blocks under SKIP_THRESHOLD_CHARS don't justify the latency.
        No summary event -> active_messages uses the char-count elision."""
        with tempfile.TemporaryDirectory() as tmp:
            store = TranscriptStore(Path(tmp) / "s.jsonl")
            body = "short thought"
            ev = _assistant_event(store, f"<scratchpad>{body}</scratchpad>")

            with mock.patch.object(sm, "_request_summary",
                                   side_effect=AssertionError("must not call")):
                sm.summarize_assistant_turn(
                    store, ev.event_id,
                    ev.payload["message"]["content"],
                    current_backend="ollama", current_model="qwen3:8b",
                )

            self.assertFalse(any(e.kind == "scratchpad_summary" for e in store.events()))
            msg = next(m for m in store.active_messages() if m.get("role") == "assistant")
            self.assertIn(f"[scratchpad elided: {len(body)} chars]", msg["content"])

    def test_too_complex_falls_back_to_elision_on_wire(self) -> None:
        """If the summarizer declines (too_complex), the event is still
        recorded (so we don't re-ask) but active_messages shows the
        char-count elision rather than the sentinel in-prompt."""
        with tempfile.TemporaryDirectory() as tmp:
            store = TranscriptStore(Path(tmp) / "s.jsonl")
            body = "x" * 2000
            ev = _assistant_event(store, f"<scratchpad>{body}</scratchpad>")

            with mock.patch.object(sm, "_request_summary",
                                   return_value=("too_complex", sm.TOO_COMPLEX_SENTINEL)):
                sm.summarize_assistant_turn(
                    store, ev.event_id,
                    ev.payload["message"]["content"],
                    current_backend="ollama", current_model="qwen3:8b",
                )

            evs = [e for e in store.events() if e.kind == "scratchpad_summary"]
            self.assertEqual(evs[0].payload["status"], "too_complex")

            msg = next(m for m in store.active_messages() if m.get("role") == "assistant")
            self.assertIn("[scratchpad elided: 2000 chars]", msg["content"])

    def test_failed_request_is_recorded_and_not_retried(self) -> None:
        """One Ollama failure shouldn't trigger a fresh HTTP call every turn.
        The failure event blocks re-attempt on the next summarize call."""
        with tempfile.TemporaryDirectory() as tmp:
            store = TranscriptStore(Path(tmp) / "s.jsonl")
            ev = _assistant_event(store, f"<scratchpad>{'x' * 2000}</scratchpad>")
            call_count = [0]

            def once_failed(*_a, **_kw):
                call_count[0] += 1
                return ("failed", "connection refused")

            with mock.patch.object(sm, "_request_summary", side_effect=once_failed):
                sm.summarize_assistant_turn(
                    store, ev.event_id,
                    ev.payload["message"]["content"],
                    current_backend="ollama", current_model="qwen3:8b",
                )
                # Second call for the same turn: idempotency check skips the HTTP.
                sm.summarize_assistant_turn(
                    store, ev.event_id,
                    ev.payload["message"]["content"],
                    current_backend="ollama", current_model="qwen3:8b",
                )
            self.assertEqual(call_count[0], 1)

    def test_env_var_disables_summarization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TranscriptStore(Path(tmp) / "s.jsonl")
            ev = _assistant_event(store, f"<scratchpad>{'x' * 2000}</scratchpad>")
            with mock.patch.dict(os.environ, {"HUMANI_SCRATCHPAD_SUMMARY": "0"}), \
                 mock.patch.object(sm, "_request_summary",
                                   side_effect=AssertionError("must not call")):
                sm.summarize_assistant_turn(
                    store, ev.event_id,
                    ev.payload["message"]["content"],
                    current_backend="ollama", current_model="qwen3:8b",
                )
            self.assertFalse(any(e.kind == "scratchpad_summary" for e in store.events()))

    def test_summary_model_default_chain(self) -> None:
        # Explicit override via env wins.
        with mock.patch.dict(os.environ, {"HUMANI_SUMMARY_MODEL": "llama3.2:3b"}, clear=False):
            self.assertEqual(sm._summary_model("ollama", "qwen3:8b"), "llama3.2:3b")
        # No override, on Ollama backend: use the current session's model.
        with mock.patch.dict(os.environ, {"HUMANI_SUMMARY_MODEL": ""}, clear=False):
            self.assertEqual(sm._summary_model("ollama", "qwen3:8b"), "qwen3:8b")
        # No override, not on Ollama: fall back to a sensible default.
        with mock.patch.dict(os.environ, {"HUMANI_SUMMARY_MODEL": ""}, clear=False):
            self.assertEqual(sm._summary_model("anthropic", "claude-opus-4-7"), "qwen3:8b")

    def test_too_complex_response_variants_are_recognized(self) -> None:
        """The sentinel is matched on the first line, trimmed and lowercased,
        so models that add a trailing period or nothing else still trip it."""
        import urllib.request as _ur

        for first_line in (
            sm.TOO_COMPLEX_SENTINEL,
            sm.TOO_COMPLEX_SENTINEL.upper(),
            sm.TOO_COMPLEX_SENTINEL + ".",
        ):
            class _R:
                def __init__(self, text): self._text = text
                def __enter__(self): return self
                def __exit__(self, *_): pass
                def read(self):
                    import json
                    return json.dumps({"message": {"content": self._text}}).encode("utf-8")
            with mock.patch.object(_ur, "urlopen", return_value=_R(first_line)):
                status, text = sm._request_summary("body", "m", "http://x")
            self.assertEqual(status, "too_complex", first_line)


if __name__ == "__main__":
    unittest.main()
