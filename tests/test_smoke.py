from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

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

    def test_provider_scoped_reasoning_and_fork_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "sessions" / "s2.jsonl"
            store = TranscriptStore(session, session_id="s2")
            ev1 = store.append(
                "turn",
                {"message": {"role": "assistant", "content": "hi", "reasoning": "secret"}},
                provider="anthropic",
                model="claude",
            )
            ev2 = store.append(
                "turn",
                {"message": {"role": "user", "content": f"mention {ev1.event_id}"}},
                provider="openai",
                model="gpt",
            )
            forked = fork_transcript(session, up_to_event_id=ev1.event_id, new_session_id="s2_fork")
            fork_events = TranscriptStore(forked).events()
            self.assertEqual([e.event_id for e in fork_events], [ev1.event_id])
            self.assertTrue(all(e.session_id == "s2_fork" for e in fork_events))

            msgs_other = store.active_messages(target_provider="openai")
            self.assertNotIn("reasoning", msgs_other[0])
            self.assertEqual(msgs_other[1]["content"], f"mention {ev1.event_id}")
            self.assertNotIn(ev2.event_id, [e.event_id for e in fork_events])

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

    def test_max_turns_recorded_and_read_truncated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            big = root / "big.txt"
            big.write_text("x" * 2000, encoding="utf-8")
            session = root / "sessions" / "s3.jsonl"
            store = TranscriptStore(session, session_id="s3")
            adapter = MockAdapter(
                [TurnResult(tool_calls=[ToolCall("c1", "read_file", {"path": "big.txt"})])]
            )
            loop = HarnessLoop(
                repo_root=root,
                adapter=adapter,
                transcript=store,
                rules_loader=RulesLoader(root),
                runner=CommandRunner(root),
                max_read_chars=200,
            )
            out = loop.step("read big", max_turns=1)
            self.assertEqual(out, "Reached max_turns limit.")
            kinds = [e.kind for e in store.events()]
            self.assertIn("truncated", kinds)
            tool_res = [e for e in store.events() if e.kind == "tool_result"][0]
            self.assertIn("truncated", tool_res.payload["content"])

    def test_user_shell_is_logged_and_reaches_model_context(self) -> None:
        from harness.adapters.anthropic_adapter import AnthropicAdapter
        from harness.adapters.gemini_adapter import GeminiAdapter

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = TranscriptStore(root / "s.jsonl", session_id="bang")
            loop = HarnessLoop(
                repo_root=root,
                adapter=MockAdapter([TurnResult(text="first"), TurnResult(text="second")]),
                transcript=store,
                rules_loader=RulesLoader(root),
                runner=CommandRunner(root),
            )
            loop.step("hi")
            res = loop.run_user_shell("echo bang-output")
            self.assertEqual(res.exit_code, 0)
            loop.step("what did that print?")

            shell_events = [e for e in store.events() if e.kind == "shell"]
            self.assertEqual(len(shell_events), 1)
            self.assertIsNone(shell_events[0].provider)

            msgs = store.active_messages()
            self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "user", "user", "assistant"])
            self.assertIn("bang-output", msgs[2]["content"])

            # Both real adapters must merge the back-to-back user messages into one turn.
            anth = AnthropicAdapter(client=object())._to_anthropic_messages(msgs[:4])
            self.assertEqual([m["role"] for m in anth], ["user", "assistant", "user"])
            self.assertIn("bang-output", anth[2]["content"])
            self.assertIn("what did that print?", anth[2]["content"])
            gem = GeminiAdapter(client=object())._to_gemini_contents(msgs[:4])
            self.assertEqual([c["role"] for c in gem], ["user", "model", "user"])
            self.assertEqual(len(gem[2]["parts"]), 2)


if __name__ == "__main__":
    unittest.main()
