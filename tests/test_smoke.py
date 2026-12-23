from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from harness.adapters.base import ToolCall, TurnResult
from harness.adapters.mock_adapter import MockAdapter
from harness.core_loop import HarnessLoop
from harness.rules_loader import RulesLoader
from harness.sandbox import CommandRunner
from harness.transcript import TranscriptStore, fork_transcript


class SmokeTest(unittest.TestCase):
    def test_loop_edit_and_fork(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "hello.txt"
            target.write_text("hello world\n", encoding="utf-8")
            (root / "AGENTS.md").write_text("# Test rules\n", encoding="utf-8")

            session = root / "sessions" / "s1.jsonl"
            store = TranscriptStore(session, session_id="s1")
            adapter = MockAdapter(
                [
                    TurnResult(
                        reasoning="Need to inspect hello.txt first.",
                        tool_calls=[ToolCall("c1", "read_file", {"path": "hello.txt"})],
                    ),
                    TurnResult(
                        reasoning="Updating greeting text.",
                        tool_calls=[
                            ToolCall(
                                "c2",
                                "edit_file",
                                {
                                    "path": "hello.txt",
                                    "old_string": "hello world",
                                    "new_string": "hello harness",
                                },
                            )
                        ],
                    ),
                    TurnResult(text="Updated hello.txt."),
                ]
            )
            loop = HarnessLoop(
                repo_root=root,
                adapter=adapter,
                transcript=store,
                rules_loader=RulesLoader(root),
                runner=CommandRunner(root),
            )
            out = loop.step("Change hello world to hello harness")
            self.assertEqual(out, "Updated hello.txt.")
            self.assertEqual(target.read_text(encoding="utf-8"), "hello harness\n")

            events = store.events()
            self.assertTrue(any(e.kind == "edit" for e in events))

            forked = fork_transcript(session, up_to_event_id=events[0].event_id)
            self.assertTrue(forked.exists())
            fork_lines = [ln for ln in forked.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(fork_lines), 1)

    def test_compaction_checkpoint_strips_foreign_reasoning(self) -> None:
        """A checkpoint written under provider A must not leak `reasoning` to provider B."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "sessions" / "compact_leak.jsonl"
            store = TranscriptStore(session, session_id="leak")

            # Simulate a compaction produced while running under "anthropic".
            # The stored messages contain Claude-specific reasoning that must not
            # survive a provider switch.
            store.append(
                "compaction",
                {
                    "messages": [
                        {
                            "role": "assistant",
                            "content": "summary",
                            "reasoning": "claude-private thought",
                        }
                    ]
                },
                provider="anthropic",
                model="claude",
            )

            same_provider = store.active_messages(target_provider="anthropic")
            self.assertEqual(same_provider[0].get("reasoning"), "claude-private thought")

            cross_provider = store.active_messages(target_provider="gemini")
            self.assertNotIn("reasoning", cross_provider[0])


class ScratchpadElisionOnWire(unittest.TestCase):
    """Big <scratchpad> blocks don't need to be re-sent to the model every
    turn -- the on-disk transcript keeps the full text for /reveal. This
    test pins the elision at the active_messages seam."""

    def test_assistant_scratchpad_is_replaced_with_short_note_on_wire(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            body = "x" * 5000
            store = TranscriptStore(Path(tmp) / "s.jsonl", session_id="elide")
            store.append("turn", {"message": {"role": "user", "content": "do it"}})
            store.append(
                "turn",
                {"message": {"role": "assistant",
                             "content": f"preface <scratchpad>{body}</scratchpad> after"}},
                provider="ollama", model="qwen3:8b",
            )
            msgs = store.active_messages()
            assistant = next(m for m in msgs if m.get("role") == "assistant")
            self.assertNotIn("xxxxx", assistant["content"])
            self.assertIn("[scratchpad elided: 5000 chars]", assistant["content"])
            # Surrounding non-scratch content is preserved.
            self.assertIn("preface", assistant["content"])
            self.assertIn("after", assistant["content"])
            # The on-disk event is untouched: /reveal still has the full text.
            raw = [e for e in store.events() if e.payload.get("message", {}).get("role") == "assistant"][0]
            self.assertIn(body, raw.payload["message"]["content"])


class OrphanToolUseHealing(unittest.TestCase):
    """Anthropic refuses a transcript where a `tool_use` has no matching
    `tool_result` right after. If the dispatch loop was interrupted between
    writing the two, the on-disk JSONL is left broken -- we fix it up at
    read time."""

    def test_orphan_tool_result_without_matching_tool_use_is_absorbed(self) -> None:
        """Mirror of the prior bug: compaction drops the assistant turn that
        issued a tool_use but keeps its tool_result. The resulting stream
        starts with a tool-role message whose id has no preceding tool_use
        and Anthropic refuses it. We convert the orphan to a user message so
        the content survives and the wire payload is valid."""
        from harness.transcript import heal_orphan_tool_calls
        messages = [
            {"role": "user", "content": "[Compacted N earlier messages]"},
            {"role": "tool", "tool_call_id": "orphan_1", "name": "run_command",
             "content": "total 42", "is_error": False},
            {"role": "user", "content": "keep going"},
        ]
        healed = heal_orphan_tool_calls(messages)
        self.assertEqual([m["role"] for m in healed], ["user", "user", "user"])
        # The orphan's content survives as user text, with a labeling prefix.
        self.assertIn("total 42", healed[1]["content"])
        self.assertIn("orphan tool_result", healed[1]["content"])
        # No tool-role messages in the output -- nothing to mismatch.
        self.assertFalse(any(m.get("role") == "tool" for m in healed))


if __name__ == "__main__":
    unittest.main()
