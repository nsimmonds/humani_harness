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


class ScratchpadElisionOnWire(unittest.TestCase):
    """Big <scratchpad> blocks don't need to be re-sent to the model every
    turn -- the on-disk transcript keeps the full text for /reveal. These
    tests pin the elision at the active_messages seam."""

    def _store_with_assistant(self, path: Path, content: str) -> TranscriptStore:
        store = TranscriptStore(path, session_id="elide")
        store.append("turn", {"message": {"role": "user", "content": "do it"}})
        store.append(
            "turn",
            {"message": {"role": "assistant", "content": content}},
            provider="ollama", model="qwen3:8b",
        )
        return store

    def test_assistant_scratchpad_is_replaced_with_short_note_on_wire(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            body = "x" * 5000
            store = self._store_with_assistant(
                Path(tmp) / "s.jsonl",
                f"preface <scratchpad>{body}</scratchpad> after",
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

    def test_unterminated_scratchpad_elides_to_end_of_message(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = self._store_with_assistant(
                Path(tmp) / "s.jsonl",
                "<scratchpad>length-cut half thought with no close",
            )
            assistant = next(
                m for m in store.active_messages() if m.get("role") == "assistant"
            )
            self.assertNotIn("length-cut half", assistant["content"])
            self.assertIn("[scratchpad elided:", assistant["content"])

    def test_user_messages_with_scratchpad_text_are_not_elided(self) -> None:
        """A user can legitimately paste or discuss `<scratchpad>` syntax.
        Only assistant content is elided."""
        with tempfile.TemporaryDirectory() as tmp:
            store = TranscriptStore(Path(tmp) / "s.jsonl", session_id="user-elide")
            store.append("turn", {"message": {
                "role": "user",
                "content": "please avoid writing <scratchpad>long</scratchpad> blocks",
            }})
            user = next(m for m in store.active_messages() if m.get("role") == "user")
            self.assertIn("<scratchpad>long</scratchpad>", user["content"])

    def test_env_var_disables_elision(self) -> None:
        import os
        with tempfile.TemporaryDirectory() as tmp:
            store = self._store_with_assistant(
                Path(tmp) / "s.jsonl",
                "pre <scratchpad>keep this</scratchpad> post",
            )
            with mock.patch.dict(os.environ, {"HUMANI_KEEP_SCRATCHPAD": "1"}):
                assistant = next(
                    m for m in store.active_messages() if m.get("role") == "assistant"
                )
            self.assertIn("keep this", assistant["content"])
            self.assertNotIn("elided", assistant["content"])


class OrphanToolUseHealing(unittest.TestCase):
    """Anthropic refuses a transcript where a `tool_use` has no matching
    `tool_result` right after. If the dispatch loop was interrupted between
    writing the two, the on-disk JSONL is left broken -- we fix it up at
    read time (and harden step() so new runs can't produce one)."""

    def _write_orphan_transcript(self, path: Path) -> None:
        """Simulate a run where the loop crashed between appending the
        assistant tool_use and the tool_result. We fabricate the on-disk
        JSONL directly instead of trying to crash step()."""
        store = TranscriptStore(path, session_id="orphan")
        store.append("turn", {"message": {"role": "user", "content": "do it"}})
        store.append(
            "turn",
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning": None,
                    "tool_calls": [
                        {"id": "call_1", "name": "run_command", "arguments": {"command": "ls"}},
                        {"id": "call_2", "name": "read_file", "arguments": {"path": "x"}},
                    ],
                }
            },
            provider="anthropic",
            model="claude-opus-4-7",
        )
        # Only one of the two tool_results made it to disk; call_2 is orphaned.
        store.append(
            "tool_result",
            {"tool_call_id": "call_1", "name": "run_command",
             "content": "ok", "is_error": False},
            provider="anthropic",
            model="claude-opus-4-7",
        )
        # Next user turn would normally be rejected because call_2 has no result.
        store.append(
            "turn", {"message": {"role": "user", "content": "keep going"}},
        )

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

    def test_active_messages_synthesizes_tool_result_for_orphan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.jsonl"
            self._write_orphan_transcript(path)

            msgs = TranscriptStore(path).active_messages(target_provider="anthropic")

            # Order must be: user, assistant(tool_calls), tool(call_1),
            # synthetic tool(call_2), user. No orphan tool_use left.
            self.assertEqual(
                [m.get("role") for m in msgs],
                ["user", "assistant", "tool", "tool", "user"],
            )
            self.assertEqual(msgs[2]["tool_call_id"], "call_1")
            self.assertEqual(msgs[3]["tool_call_id"], "call_2")
            self.assertTrue(msgs[3]["is_error"])
            self.assertIn("synthetic", msgs[3]["content"])

    def test_dispatch_error_still_appends_a_tool_result(self) -> None:
        """When _dispatch_tool raises, step() must still write a tool_result
        for every tool_call -- otherwise the on-disk transcript is the
        source of a future 400."""
        from harness.adapters.base import TurnResult, ToolCall

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = TranscriptStore(root / "s.jsonl", session_id="exc")
            adapter = MockAdapter([
                TurnResult(tool_calls=[ToolCall("call_x", "read_file", {"path": "nope"})]),
                TurnResult(text="recovered"),
            ])
            loop = HarnessLoop(
                repo_root=root,
                adapter=adapter,
                transcript=store,
                rules_loader=RulesLoader(root),
                runner=CommandRunner(root),
            )
            # Force the dispatcher to raise rather than return a neat error.
            def boom(*a, **kw):
                raise RuntimeError("simulated dispatch failure")
            loop._dispatch_tool = boom  # type: ignore[assignment]

            out = loop.step("try")
            self.assertEqual(out, "recovered")

            kinds_and_ids = [
                (e.kind, e.payload.get("tool_call_id"))
                for e in store.events()
                if e.kind == "tool_result"
            ]
            self.assertEqual(kinds_and_ids, [("tool_result", "call_x")])
            tr = [e for e in store.events() if e.kind == "tool_result"][0]
            self.assertTrue(tr.payload["is_error"])
            self.assertIn("simulated dispatch failure", tr.payload["content"])


if __name__ == "__main__":
    unittest.main()
