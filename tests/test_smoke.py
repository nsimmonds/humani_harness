from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from harness.adapters.base import ToolCall, TurnResult
from harness.adapters.mock_adapter import MockAdapter
from harness.core_loop import HarnessLoop, _reject_heredoc
from harness.rules_loader import RulesLoader
from harness.sandbox import CommandRunner
from harness.transcript import TranscriptStore, fork_transcript


class SmokeTest(unittest.TestCase):
    def test_edit_followups_cover_success_and_failure_before_next_request(self) -> None:
        from harness.edit_ops import plan_undo

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            store = TranscriptStore(root / "s.jsonl")
            adapter = MockAdapter([
                TurnResult(tool_calls=[
                    ToolCall("created", "edit_file", {
                        "path": "new.txt", "old_string": "", "new_string": "hello",
                    }),
                    ToolCall("failed", "edit_file", {
                        "path": "missing.txt", "old_string": "old", "new_string": "new",
                    }),
                    ToolCall("read", "read_file", {"path": "new.txt"}),
                ]),
                TurnResult(text="Created new.txt; the second edit failed."),
            ])
            loop = HarnessLoop(root, adapter, store, RulesLoader(root), CommandRunner(root))
            with mock.patch.object(adapter, "complete", wraps=adapter.complete) as complete:
                self.assertEqual(loop.step("Edit two files", max_turns=1),
                                 "Created new.txt; the second edit failed.")

            self.assertEqual(complete.call_count, 2)
            _, messages, tools = complete.call_args.args
            self.assertEqual(tools, [])
            self.assertEqual([m["role"] for m in messages[-5:]],
                             ["tool", "tool", "tool", "user", "user"])
            self.assertEqual([m["is_error"] for m in messages[-5:-2]], [False, True, False])
            self.assertEqual([m["content"] for m in messages[-2:]],
                             ["Summarize what was just edited"] * 2)
            turn_id, files = plan_undo(store.events(), root)
            self.assertEqual(turn_id, store.events()[0].event_id)
            self.assertEqual([file.path for file in files], [root / "new.txt"])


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


class ScratchpadSummarySurvivesElision(unittest.TestCase):
    """The <scratchpad_summary> tag is the durable continuity channel:
    its content must still be visible to the model on the next turn, even
    though sibling <scratchpad> blocks are stripped. If this ever breaks,
    the model loses the one place it was told to write cross-turn rationale."""

    def test_summary_tag_passes_through_while_scratchpad_is_elided(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TranscriptStore(Path(tmp) / "s.jsonl", session_id="sumtag")
            store.append("turn", {"message": {"role": "user", "content": "go"}})
            store.append(
                "turn",
                {"message": {"role": "assistant", "content": (
                    "<scratchpad>noisy internal reasoning here</scratchpad>"
                    "<scratchpad_summary>pursuing hypothesis X because Y</scratchpad_summary>"
                    " done"
                )}},
                provider="ollama", model="qwen3:8b",
            )
            assistant = next(m for m in store.active_messages() if m.get("role") == "assistant")
            self.assertNotIn("noisy internal reasoning", assistant["content"])
            self.assertIn("[scratchpad elided:", assistant["content"])
            self.assertIn("<scratchpad_summary>pursuing hypothesis X because Y</scratchpad_summary>",
                          assistant["content"])

    def test_system_prompt_advertises_the_summary_tag(self) -> None:
        # If the prompt stops mentioning the tag, models won't use it and
        # the whole continuity mechanism silently reverts to "write it
        # outside the scratchpad, pretty please".
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "AGENTS.md").write_text("# rules\n", encoding="utf-8")
            store = TranscriptStore(root / "s.jsonl", session_id="sp")
            loop = HarnessLoop(
                repo_root=root,
                adapter=MockAdapter([TurnResult(text="ok")]),
                transcript=store,
                rules_loader=RulesLoader(root),
                runner=CommandRunner(root),
            )
            prompt = loop._system_prompt()
            self.assertIn("<scratchpad_summary>", prompt)
            # Persistence itself is verified by the transcript replay test above,
            # independently of how the prompt explains it.


class HeredocGuard(unittest.TestCase):
    """A truncated heredoc in a model-generated tool call is silently
    destructive: the shell either hangs on a missing sentinel or runs a
    half-written payload. We refuse the shape before dispatch and force
    file writes through edit_file."""

    def test_reject_heredoc_recognizes_common_shapes_and_leaves_normal_commands_alone(self) -> None:
        # Quoted, unquoted, dash-stripped, and herestring variants all trip the guard.
        self.assertIsNotNone(_reject_heredoc("cat > f.py << 'PYEOF'\nbody\nPYEOF"))
        self.assertIsNotNone(_reject_heredoc("cat > f.py <<EOF\nbody\nEOF"))
        self.assertIsNotNone(_reject_heredoc("cat > f.py <<-END\n\tbody\n\tEND"))
        self.assertIsNotNone(_reject_heredoc('python <<"PY"\nprint(1)\nPY'))
        self.assertIsNotNone(_reject_heredoc("grep foo <<< 'bar'"))
        # Normal commands -- including ones containing `<` or `<<` in quoted
        # argument text that isn't a redirection -- must not trip.
        self.assertIsNone(_reject_heredoc("ls -la"))
        self.assertIsNone(_reject_heredoc("echo 'a < b'"))
        self.assertIsNone(_reject_heredoc("git log --oneline | head -5"))

    def test_run_command_dispatch_refuses_heredoc_without_invoking_runner(self) -> None:
        # Integration check: the guard fires at the core_loop seam, so the
        # sandbox never sees the command and the workspace can't be mangled.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "AGENTS.md").write_text("# rules\n", encoding="utf-8")
            store = TranscriptStore(root / "s.jsonl", session_id="hd")
            runner = CommandRunner(root)
            with mock.patch.object(runner, "run") as run_mock:
                adapter = MockAdapter([
                    TurnResult(tool_calls=[ToolCall(
                        "c1", "run_command",
                        {"command": "cat > tests/x.py << 'PYEOF'\nprint(1)\nPYEOF"},
                    )]),
                    TurnResult(text="ack"),
                ])
                loop = HarnessLoop(
                    repo_root=root,
                    adapter=adapter,
                    transcript=store,
                    rules_loader=RulesLoader(root),
                    runner=runner,
                )
                out = loop.step("write a file")
            self.assertEqual(out, "ack")
            run_mock.assert_not_called()
            # The tool_result the model saw must flag the refusal, not a success.
            tool_results = [e for e in store.events() if e.kind == "tool_result"]
            self.assertEqual(len(tool_results), 1)
            self.assertTrue(tool_results[0].payload.get("is_error"))
            self.assertIn("heredoc", tool_results[0].payload["content"].lower())

    def test_run_command_result_includes_native_tool_hint(self) -> None:
        # Every successful run_command tells the model which native tools
        # could replace it, so it can stop shelling out for common tasks.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "AGENTS.md").write_text("# rules\n", encoding="utf-8")
            store = TranscriptStore(root / "s.jsonl", session_id="hint")
            runner = CommandRunner(root)
            with mock.patch.object(runner, "run") as run_mock:
                from harness.sandbox import CommandResult

                run_mock.return_value = CommandResult(
                    command="echo hi", exit_code=0, stdout="hi\n", stderr=""
                )
                adapter = MockAdapter([
                    TurnResult(tool_calls=[ToolCall("c1", "run_command", {"command": "echo hi"})]),
                    TurnResult(text="ack"),
                ])
                loop = HarnessLoop(
                    repo_root=root,
                    adapter=adapter,
                    transcript=store,
                    rules_loader=RulesLoader(root),
                    runner=runner,
                )
                loop.step("say hi")
            tool_results = [e for e in store.events() if e.kind == "tool_result"]
            self.assertEqual(len(tool_results), 1)
            content = tool_results[0].payload["content"]
            self.assertIn("instead of calling run_command, consider native tools", content)


class ScratchpadEnforcement(unittest.TestCase):
    def test_tool_only_completion_dispatches_without_scratchpad_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "example.txt").write_text("example", encoding="utf-8")
            store = TranscriptStore(root / "s.jsonl")
            adapter = MockAdapter([
                TurnResult(tool_calls=[ToolCall("read", "read_file", {"path": "example.txt"})]),
                TurnResult(text="<scratchpad>\n</scratchpad>\nDone"),
            ])
            shown = []
            loop = HarnessLoop(root, adapter, store, RulesLoader(root), CommandRunner(root),
                               require_scratchpad=True, on_event=shown.append)

            self.assertTrue(loop.step("Read the file", max_turns=2).endswith("Done"))
            events = store.events()
            self.assertFalse(any(e.kind == "scratchpad_rejected" for e in events))
            results = [e.payload for e in events if e.kind == "tool_result"]
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["tool_call_id"], "read")
            self.assertEqual(results[0]["content"], "example")
            self.assertFalse(results[0]["is_error"])
            self.assertTrue(any(e["kind"] == "tool_start" for e in shown))

    def test_empty_completion_uses_silent_turn_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = TranscriptStore(root / "s.jsonl")
            adapter = MockAdapter([TurnResult(), TurnResult()])
            loop = HarnessLoop(root, adapter, store, RulesLoader(root), CommandRunner(root),
                               require_scratchpad=True)

            with mock.patch.object(adapter, "complete", wraps=adapter.complete) as complete:
                self.assertEqual(loop.step("Go", max_turns=1), "The model ended without a visible reply.")
            self.assertEqual(complete.call_count, 2)
            self.assertEqual(complete.call_args.args[2], [])
            events = store.events()
            self.assertFalse(any(e.kind == "scratchpad_rejected" for e in events))
            self.assertEqual(sum(bool(e.payload.get("status_recovery")) for e in events), 1)

    def test_rejected_reply_is_audit_only_and_retry_keeps_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = TranscriptStore(root / "s.jsonl")
            shown = []
            adapter = MockAdapter([
                TurnResult(text="Rejected text", tool_calls=[ToolCall("bad", "run_command", {})]),
                TurnResult(text="<scratchpad>\nunneeded this turn\n</scratchpad>",
                           tool_calls=[ToolCall("good", "read_file", {})]),
                TurnResult(text="<scratchpad>\nunneeded this turn\n</scratchpad>\nDone"),
            ])
            loop = HarnessLoop(root, adapter, store, RulesLoader(root), CommandRunner(root),
                               require_scratchpad=True, on_event=shown.append)
            with mock.patch.object(loop, "_dispatch_tool", return_value=("ok", False)) as dispatch:
                self.assertTrue(loop.step("Go", max_turns=2).endswith("Done"))
            self.assertEqual([call.args[0] for call in dispatch.call_args_list], ["read_file"])
            rejected = [e for e in store.events() if e.kind == "scratchpad_rejected"]
            self.assertEqual(len(rejected), 1)
            self.assertTrue(rejected[0].payload["aborted_early"])
            self.assertEqual(rejected[0].payload["content"], "Rejected text")
            self.assertNotIn("Rejected text", repr(store.active_messages()))
            self.assertNotIn("Rejected text", repr(shown))
            self.assertIn("Done", repr(shown))

    def test_split_opening_tag_aborts_on_mismatch_and_resumes_live_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = TranscriptStore(root / "s.jsonl")
            shown = []
            adapter = MockAdapter([])
            attempts = 0

            def complete(_prompt, _messages, _tools, on_event):
                nonlocal attempts
                attempts += 1
                on_event({"kind": "text", "delta": "<scratchpad"})
                self.assertEqual(shown, [])
                if attempts == 1:
                    on_event({"kind": "text", "delta": "_summary>"})
                    self.fail("The mismatched chunk should abort the stream")
                on_event({"kind": "text", "delta": ">"})
                self.assertEqual([event["delta"] for event in shown], ["<scratchpad", ">"])
                on_event({"kind": "text", "delta": "unneeded this turn</scratchpad>\nDone"})
                self.assertEqual(shown[-1]["delta"], "unneeded this turn</scratchpad>\nDone")
                return TurnResult(text="<scratchpad>unneeded this turn</scratchpad>\nDone")

            loop = HarnessLoop(root, adapter, store, RulesLoader(root), CommandRunner(root),
                               require_scratchpad=True, on_event=shown.append)
            with mock.patch.object(adapter, "complete", side_effect=complete):
                self.assertEqual(
                    loop.step("Go", max_turns=1), "<scratchpad>unneeded this turn</scratchpad>\nDone",
                )
            self.assertEqual(attempts, 2)

    def test_incomplete_or_summary_only_openers_fail_after_one_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = TranscriptStore(root / "s.jsonl")
            adapter = MockAdapter([
                TurnResult(text="<scratchpad"),
                TurnResult(text="<scratchpad_summary>Not a marker</scratchpad_summary>"),
            ])
            loop = HarnessLoop(root, adapter, store, RulesLoader(root), CommandRunner(root),
                               require_scratchpad=True)
            with mock.patch.object(adapter, "complete", wraps=adapter.complete) as complete:
                self.assertIn("reply was rejected", loop.step("Go", max_turns=1))
            self.assertEqual(complete.call_count, 2)
            self.assertEqual(sum(e.kind == "scratchpad_rejected" for e in store.events()), 2)
            self.assertEqual(sum(bool(e.payload.get("scratchpad_recovery")) for e in store.events()), 1)


if __name__ == "__main__":
    unittest.main()
