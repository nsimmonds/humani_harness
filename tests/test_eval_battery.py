from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from harness.adapters.base import ToolCall, TurnResult
from harness.adapters.mock_adapter import MockAdapter
from harness.core_loop import HarnessLoop
from harness.edit_ops import apply_substring_edit
from harness.rules_loader import RulesLoader
from harness.sandbox import CommandRunner
from harness.transcript import TranscriptStore


class EvalBattery(unittest.TestCase):
    def test_edit_whitespace_fallback_and_escape_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "sample.py"
            target.write_text("def greet():\n    return   'hi'\n", encoding="utf-8")

            ok = apply_substring_edit(
                {
                    "path": "sample.py",
                    "old_string": "def greet():\n return 'hi'",
                    "new_string": "def greet():\n    return 'hello'",
                },
                root,
            )
            self.assertTrue(ok.applied)
            self.assertEqual(ok.match_mode, "whitespace")

            escaped = apply_substring_edit(
                {"path": "../outside.txt", "old_string": "a", "new_string": "b"},
                root,
            )
            self.assertFalse(escaped.applied)
            self.assertEqual(escaped.match_mode, "none")

    def test_switch_adapter_strips_foreign_reasoning_and_keeps_startup_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "AGENTS.md").write_text("RULE_ALPHA\n", encoding="utf-8")
            store = TranscriptStore(root / "s.jsonl", session_id="swap")

            first = MockAdapter(
                [
                    TurnResult(
                        reasoning="claude-only thought",
                        tool_calls=[ToolCall("t1", "read_file", {"path": "AGENTS.md"})],
                    ),
                    TurnResult(text="read rules"),
                ],
                name="claude-test",
            )
            first.provider = "anthropic"

            second = MockAdapter([TurnResult(text="switched ok")], name="local-test")
            second.provider = "openai"

            loop = HarnessLoop(
                repo_root=root,
                adapter=first,
                transcript=store,
                rules_loader=RulesLoader(root),
                runner=CommandRunner(root),
            )
            self.assertEqual(loop.step("inspect rules"), "read rules")

            loop.switch_adapter(second)
            # Before the new provider replies, every assistant message is foreign.
            replay = store.active_messages(target_provider=second.provider)
            assistant_msgs = [m for m in replay if m.get("role") == "assistant"]
            self.assertTrue(assistant_msgs)
            self.assertTrue(all("reasoning" not in m for m in assistant_msgs))

            self.assertEqual(loop.step("continue"), "switched ok")
            msgs = store.active_messages(target_provider=second.provider)
            startup_rules = [
                m for m in msgs if m["role"] == "user" and "RULE_ALPHA" in m["content"]
            ]
            self.assertEqual(len(startup_rules), 1)
            self.assertEqual(msgs[0], startup_rules[0])
            self.assertNotIn("RULE_ALPHA", loop._system_prompt())

    def test_compaction_checkpoint_preserves_tail_and_drops_old_turns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = TranscriptStore(root / "s.jsonl", session_id="compact")
            adapter = MockAdapter(
                [
                    TurnResult(text="one", input_tokens=100),
                    TurnResult(text="two", input_tokens=7_500),
                    TurnResult(text="three", input_tokens=200),
                ]
            )
            loop = HarnessLoop(
                repo_root=root,
                adapter=adapter,
                transcript=store,
                rules_loader=RulesLoader(root),
                runner=CommandRunner(root),
            )
            self.assertEqual(loop.step("m1"), "one")
            self.assertEqual(loop.step("m2"), "two")
            self.assertEqual(loop.step("m3"), "three")

            kinds = [e.kind for e in store.events()]
            self.assertIn("compaction", kinds)
            active = store.active_messages()
            self.assertNotIn({"role": "user", "content": "m1"}, active)
            self.assertEqual(active[-2], {"role": "user", "content": "m3"})
            self.assertEqual(active[-1]["content"], "three")


if __name__ == "__main__":
    unittest.main()
