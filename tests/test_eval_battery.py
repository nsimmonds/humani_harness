from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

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

    def test_compaction_archives_prefix_and_events_still_return_everything(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "s.jsonl"
            store = TranscriptStore(path, session_id="arch")
            for i in range(5):
                store.append("turn", {"message": {"role": "user", "content": f"m{i}"}})
            cut = store.append("compaction", {"messages": []})
            store.append("turn", {"message": {"role": "user", "content": "after"}})
            full_before = [e.event_id for e in store.events()]

            archive = store.archive_prefix(before_event_id=cut.event_id)
            self.assertIsNotNone(archive)
            self.assertTrue(archive.name.endswith(".jsonl.1.gz"))

            # Live file holds only the compaction event and what follows it.
            live_lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(live_lines), 2)
            self.assertIn("after", live_lines[-1])

            # events() still returns the full history in order.
            self.assertEqual([e.event_id for e in store.events()], full_before)
            self.assertEqual(store.events()[0].payload["message"]["content"], "m0")

    def test_active_messages_does_not_decompress_archives(self) -> None:
        # The context path must read only the live tail once a compaction
        # checkpoint leads the live file -- archive decompression is for
        # historical queries (events(), /reveal, /fork), not every turn.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "s.jsonl"
            store = TranscriptStore(path, session_id="hot")
            store.append("turn", {"message": {"role": "user", "content": "m0"}})
            cut = store.append("compaction", {"messages": [{"role": "user", "content": "ck"}]})
            store.append("turn", {"message": {"role": "user", "content": "after"}})
            store.archive_prefix(before_event_id=cut.event_id)

            with mock.patch(
                "harness.transcript.gzip.open",
                side_effect=AssertionError("active_messages decompressed an archive"),
            ):
                msgs = store.active_messages()
            self.assertEqual([m["content"] for m in msgs], ["ck", "after"])

    def test_second_archive_gets_next_number_and_merges_in_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = TranscriptStore(root / "s.jsonl", session_id="multi")
            store.append("turn", {"message": {"role": "user", "content": "a"}})
            c1 = store.append("compaction", {"messages": []})
            store.append("turn", {"message": {"role": "user", "content": "b"}})
            c2 = store.append("compaction", {"messages": []})
            store.append("turn", {"message": {"role": "user", "content": "c"}})

            a1 = store.archive_prefix(before_event_id=c1.event_id)
            # Archive up to c2 now spans the first archive's remainder too.
            a2 = store.archive_prefix(before_event_id=c2.event_id)
            self.assertTrue(a1.name.endswith(".jsonl.1.gz"))
            self.assertTrue(a2.name.endswith(".jsonl.2.gz"))

            contents = [
                e.payload["message"]["content"]
                for e in store.events()
                if e.kind == "turn"
            ]
            self.assertEqual(contents, ["a", "b", "c"])

    def test_archive_prefix_without_cut_archives_whole_live_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = TranscriptStore(root / "s.jsonl", session_id="whole")
            store.append("turn", {"message": {"role": "user", "content": "x"}})
            archive = store.archive_prefix()
            self.assertIsNotNone(archive)
            self.assertFalse(store.events()[0].kind != "turn")
            self.assertEqual(store.events()[0].payload["message"]["content"], "x")
            self.assertIsNone(store.archive_prefix())  # nothing left to archive

    def test_fork_includes_archived_events(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_path = root / "s.jsonl"
            store = TranscriptStore(src_path, session_id="forkme")
            store.append("turn", {"message": {"role": "user", "content": "old"}})
            cut = store.append("compaction", {"messages": []})
            store.append("turn", {"message": {"role": "user", "content": "new"}})
            store.archive_prefix(before_event_id=cut.event_id)

            from harness.transcript import fork_transcript

            dest = fork_transcript(src_path, new_session_id="forked")
            forked = TranscriptStore(dest).events()
            contents = [e.payload["message"]["content"] for e in forked if e.kind == "turn"]
            self.assertEqual(contents, ["old", "new"])
            self.assertTrue(all(e.session_id == "forked" for e in forked))


if __name__ == "__main__":
    unittest.main()
