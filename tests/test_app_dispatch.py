from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from harness import app as app_mod
from harness.adapters.base import ToolCall, TurnResult
from harness.adapters.mock_adapter import MockAdapter
from harness.ui import Palette


def _state(tmp: Path) -> app_mod.ReplState:
    """Build a minimal ReplState using the mock backend so no network is touched."""
    palette = Palette.make(False)
    return app_mod._build_repl_state(
        repo=tmp,
        session_path=tmp / "s.jsonl",
        backend="mock",
        model="mock-1",
        auto_approve=True,
        palette=palette,
        color_force=False,
    )


class UndoEdits(unittest.TestCase):
    def test_undo_rechecks_all_files_after_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.object(app_mod, "MEMORY_PATH", root / "memory.db"):
                state = _state(root)
            self.addCleanup(state.loop.tool_result_store.close)
            self.addCleanup(state.loop.memory_store.user.close)
            state.store.append("turn", {"message": {"role": "user", "content": "edit"}})
            for path in ("a.txt", "b.txt"):
                output, error = state.loop._dispatch_tool("edit_file", {
                    "path": path, "old_string": "", "new_string": "created",
                })
                self.assertFalse(error, output)

            def confirm():
                (root / "a.txt").write_text("human edit", encoding="utf-8")
                return "y"

            out = io.StringIO()
            with (mock.patch.object(app_mod, "_read_approval_key", side_effect=confirm),
                  mock.patch("sys.stdout", out)):
                app_mod.dispatch_repl_command(state, "/undo")
            self.assertIn("changed after the preview", out.getvalue())
            self.assertEqual((root / "a.txt").read_text(encoding="utf-8"), "human edit")
            self.assertEqual((root / "b.txt").read_text(encoding="utf-8"), "created")
            self.assertFalse(any(event.kind == "undo" for event in state.store.events()))

    def test_undo_preserves_existing_work_and_removes_created_file(self) -> None:
        from harness.edit_ops import plan_undo

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.object(app_mod, "MEMORY_PATH", root / "memory.db"):
                state = _state(root)
            self.addCleanup(state.loop.tool_result_store.close)
            self.addCleanup(state.loop.memory_store.user.close)
            existing = root / "existing.txt"
            original = b"user work\r\noriginal"
            existing.write_bytes(original)
            state.store.append("turn", {"message": {"role": "user", "content": "edit"}})
            for path, old, new in (
                ("existing.txt", "original", "first"),
                ("new.txt", "", "created"),
                ("existing.txt", "first", "second"),
            ):
                output, error = state.loop._dispatch_tool("edit_file", {
                    "path": path, "old_string": old, "new_string": new,
                })
                self.assertFalse(error, output)

            with mock.patch.object(app_mod, "_read_approval_key", return_value=None):
                app_mod.dispatch_repl_command(state, "/undo")
            self.assertTrue((root / "new.txt").exists())
            self.assertTrue(existing.read_bytes().endswith(b"second"))

            with mock.patch.object(app_mod, "_read_approval_key", return_value="y"):
                app_mod.dispatch_repl_command(state, "/undo")
            self.assertEqual(existing.read_bytes(), original)
            self.assertFalse((root / "new.txt").exists())
            self.assertIn("undid Humani", state.store.active_messages()[-1]["content"])
            with self.assertRaisesRegex(ValueError, "already been undone"):
                plan_undo(state.store.events(), root)


class DispatchUsesLiveModuleLookup(unittest.TestCase):
    """The loop should call handlers via `sys.modules[__name__]`, so swapping
    a handler on the module after the dispatcher was imported takes effect
    immediately — this is what makes `/reload` reshape REPL behavior."""

    def test_rebinding_handle_prompt_after_import_is_observed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            s = _state(Path(tmp))
            original = app_mod.handle_prompt
            captured: list[str] = []

            def new_handler(state, line):
                captured.append(line)

            try:
                app_mod.handle_prompt = new_handler  # simulate what /reload does
                app_mod.dispatch_repl_command(s, "hello world")
            finally:
                app_mod.handle_prompt = original

            self.assertEqual(captured, ["hello world"])


class PlanMode(unittest.TestCase):
    def test_plan_restricts_model_tools_until_explicit_exit(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        with mock.patch.object(app_mod, "MEMORY_PATH", Path(temp.name) / "memory.db"):
            root = Path(temp.name)
            state = _state(root)
            self.addCleanup(state.loop.memory_store.user.close)
            self.addCleanup(state.loop.tool_result_store.close)
            target = root / "unexpected.txt"
            adapter = MockAdapter([
                TurnResult(text="<scratchpad>\nunneeded this turn\n</scratchpad>", tool_calls=[
                    ToolCall("edit", "edit_file", {
                        "path": target.name, "old_string": "", "new_string": "unexpected",
                    }),
                    ToolCall("inspect", "subagent", {"prompt": "Inspect the workspace"}),
                ]),
                TurnResult(text="<scratchpad>\nunneeded this turn\n</scratchpad>\nProposed plan"),
                TurnResult(text="<scratchpad>\nunneeded this turn\n</scratchpad>\nPlan revised"),
            ])
            state.loop.switch_adapter(adapter)
            with (
                mock.patch.object(adapter, "complete", wraps=adapter.complete) as complete,
                mock.patch.object(state.loop, "_plan_subagent", return_value=("Findings", False)) as child,
                mock.patch.object(app_mod, "CtrlBPoller"),
                mock.patch("sys.stdout", io.StringIO()),
            ):
                app_mod.dispatch_repl_command(state, "/plan Inspect the workspace")
                app_mod.dispatch_repl_command(state, "Revise the plan")
                self.assertTrue(state.loop.plan_mode)
                self.assertEqual(complete.call_count, 3)
                for call in complete.call_args_list:
                    self.assertEqual([spec["name"] for spec in call.args[2]], ["subagent"])
                child.assert_called_once_with({"prompt": "Inspect the workspace"})
                self.assertFalse(target.exists())
                results = {event.payload["tool_call_id"]: event.payload
                           for event in state.store.events() if event.kind == "tool_result"}
                self.assertTrue(results["edit"]["is_error"])
                self.assertFalse(results["inspect"]["is_error"])
                self.assertEqual(results["inspect"]["content"], "Findings")

                app_mod.dispatch_repl_command(state, "/plan off")
                self.assertFalse(state.loop.plan_mode)
                self.assertEqual(complete.call_count, 3)
                self.assertIn("edit_file", {spec["name"] for spec in state.loop.model_tools()})

            transitions = [event.payload["enabled"] for event in state.store.events()
                           if event.kind == "plan_mode"]
            self.assertEqual(transitions, [True, False])


class PeriodicHelpTips(unittest.TestCase):
    def test_tips_rotate_every_tenth_model_prompt(self) -> None:
        state = SimpleNamespace(
            palette=Palette.make(False),
            progress=None,
            loop=SimpleNamespace(step=mock.Mock(return_value="ok")),
        )
        command = app_mod.slash_commands.SlashCommand("Example command.", "handle_help")
        with (
            mock.patch.object(app_mod.slash_commands, "SLASH_COMMANDS", {"/example": command}),
            mock.patch.object(app_mod, "_model_tool_help", return_value="Available tools:\n- example_tool: Example tool."),
            mock.patch.object(app_mod, "CtrlBPoller"),
            mock.patch.object(app_mod, "handle_help") as help_handler,
            mock.patch.object(app_mod, "handle_shell") as shell_handler,
            mock.patch.object(app_mod, "_premium_swap") as premium_swap,
            mock.patch.object(app_mod, "_downgrade_swap") as downgrade_swap,
        ):
            for count in range(1, 31):
                with mock.patch("sys.stdout", io.StringIO()) as output:
                    app_mod.dispatch_repl_command(state, "/example")
                    app_mod.dispatch_repl_command(state, "!example")
                    line = {10: "??sample", 20: "!!sample"}.get(count, "sample")
                    app_mod.dispatch_repl_command(state, line)
                tips = [line.removeprefix("tip: ") for line in output.getvalue().splitlines()
                        if line.startswith("tip: ")]
                self.assertEqual(len(tips), int(count % 10 == 0), count)
                if tips:
                    self.assertTrue(tips[0].startswith("example_tool:" if count == 20 else "/example"))
                premium_swap.assert_called_with(state, enabled=count == 20)
                downgrade_swap.assert_called_with(state, enabled=count == 10)

        self.assertEqual(state.loop.step.call_args_list, [mock.call("sample")] * 30)
        self.assertEqual(help_handler.call_count, 30)
        self.assertEqual(shell_handler.call_count, 30)


class LineBreakTokenInHandlePrompt(unittest.TestCase):
    """`///` in user input becomes a literal newline before reaching the model.
    Commands and shell dispatches must not be affected (they don't go through
    handle_prompt)."""

    def test_triple_slash_becomes_newline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            s = _state(Path(tmp))
            captured: list[str] = []
            # Patch step() to capture the prompt it receives.
            with mock.patch.object(s.loop, "step", side_effect=lambda t: captured.append(t) or "ok"):
                with mock.patch("sys.stdout", io.StringIO()):
                    app_mod.handle_prompt(s, "first line///second line///third")
            self.assertEqual(captured, ["first line\nsecond line\nthird"])

    def test_token_not_expanded_in_shell_commands(self) -> None:
        """`!` goes through handle_shell, not handle_prompt, so `///` inside
        a shell command string must survive verbatim."""
        with tempfile.TemporaryDirectory() as tmp:
            s = _state(Path(tmp))
            captured: list[str] = []
            with mock.patch.object(s.loop, "run_user_shell",
                                   side_effect=lambda c: captured.append(c) or mock.MagicMock(
                                       stdout="", stderr="", exit_code=0,
                                       timed_out=False, truncated=False)):
                with mock.patch("sys.stdout", io.StringIO()):
                    app_mod.handle_shell(s, "echo a///b")
            self.assertEqual(captured, ["echo a///b"])


class HandleRevealReadsTranscript(unittest.TestCase):
    """/reveal is retroactive: it dumps the last assistant turn's
    <scratchpad> content from the transcript on disk. The previous
    "flip a flag that affects future turns" behavior was useless at the
    moment the user would type /reveal."""

    def _state_with_assistant_turn(self, tmp: Path, content: str):
        s = _state(Path(tmp))
        s.store.append("turn", {"message": {"role": "user", "content": "hi"}})
        s.store.append(
            "turn",
            {"message": {"role": "assistant", "content": content}},
            provider="ollama", model="qwen3:8b",
        )
        return s

    def test_reveal_prints_last_turns_scratchpad_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            s = self._state_with_assistant_turn(
                Path(tmp),
                "preface <scratchpad>plan: first do X then Y</scratchpad> ok",
            )
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                app_mod.handle_reveal(s)
            out = buf.getvalue()
            self.assertIn("plan: first do X then Y", out)
            self.assertIn("qwen3:8b", out)

    def test_reveal_handles_multiple_scratchpads_in_one_turn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            s = self._state_with_assistant_turn(
                Path(tmp),
                "<scratchpad>first</scratchpad> text <scratchpad>second</scratchpad>",
            )
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                app_mod.handle_reveal(s)
            out = buf.getvalue()
            self.assertIn("first", out)
            self.assertIn("second", out)
            self.assertIn("1/2", out)
            self.assertIn("2/2", out)

    def test_reveal_handles_unterminated_scratchpad(self) -> None:
        """A length-cut turn may have an open tag with no close -- we still
        want the content."""
        with tempfile.TemporaryDirectory() as tmp:
            s = self._state_with_assistant_turn(
                Path(tmp),
                "<scratchpad>half a thought that never finished",
            )
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                app_mod.handle_reveal(s)
            self.assertIn("half a thought that never finished", buf.getvalue())

    def test_reveal_says_so_when_no_scratchpad_in_last_turn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            s = self._state_with_assistant_turn(Path(tmp), "Just a plain answer.")
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                app_mod.handle_reveal(s)
            self.assertIn("no <scratchpad>", buf.getvalue().lower())

    def test_reveal_says_so_before_any_assistant_turn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            s = _state(Path(tmp))
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                app_mod.handle_reveal(s)
            self.assertIn("No assistant turn", buf.getvalue())


class HandleModelSwitchFailure(unittest.TestCase):
    """A failed /model (e.g. missing SDK) must not leave state pointing at
    the new backend while the loop still runs the old adapter. And the
    error should tell the user how to fix a missing SDK, not just that the
    module is missing."""

    def test_failed_switch_leaves_state_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            s = _state(Path(tmp))  # mock / mock-1
            original_adapter = s.loop.adapter
            buf = io.StringIO()
            with mock.patch(
                "harness.reloader.make_adapter",
                side_effect=RuntimeError("anthropic backend needs the `anthropic` package: pip install anthropic"),
            ), mock.patch("sys.stdout", buf):
                app_mod.handle_model_switch(s, "/model anthropic")
            self.assertEqual(s.backend, "mock")
            self.assertEqual(s.model, "mock-1")
            self.assertIs(s.loop.adapter, original_adapter)
            self.assertIn("Switch failed", buf.getvalue())
            self.assertIn("pip install anthropic", buf.getvalue())

    def test_missing_sdk_import_error_becomes_pip_hint(self) -> None:
        # reloader.make_adapter must translate a lazy-import ImportError
        # into a RuntimeError naming the pip package to install.
        import sys
        from harness import reloader

        # Simulate `anthropic` not being installed by injecting an ImportError
        # on the lazy import inside make_adapter.
        with mock.patch.dict(sys.modules, {"anthropic": None}):
            with self.assertRaises(RuntimeError) as cm:
                reloader.make_adapter("anthropic", "claude-opus-4-7")
        self.assertIn("pip install anthropic", str(cm.exception))


class HandlePromptReplyPrinting(unittest.TestCase):
    """Regression: the model's reply was shown twice on a TTY -- once by
    TextProgress streaming `text` deltas live, then again by handle_prompt
    printing `reply` at turn end. handle_prompt must defer when the progress
    formatter already streams text."""

    def test_no_double_print_when_progress_streams_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            s = _state(Path(tmp))

            class FakeStreamingProgress:
                streams_text = True
                def __call__(self, _event): pass

            s.progress = FakeStreamingProgress()
            buf = io.StringIO()
            with mock.patch.object(s.loop, "step", return_value="hello world"):
                with mock.patch("sys.stdout", buf):
                    app_mod.handle_prompt(s, "hi")
            self.assertNotIn("hello world", buf.getvalue())

    def test_prints_reply_when_progress_does_not_stream(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            s = _state(Path(tmp))

            class FakeNullProgress:
                streams_text = False
                def __call__(self, _event): pass

            s.progress = FakeNullProgress()
            buf = io.StringIO()
            with mock.patch.object(s.loop, "step", return_value="hello world"):
                with mock.patch("sys.stdout", buf):
                    app_mod.handle_prompt(s, "hi")
            self.assertIn("hello world", buf.getvalue())


class PremiumPrefix(unittest.TestCase):
    """`!!<prompt>` triggers a one-shot adapter swap to the premium target
    (configured via HUMANI_PREMIUM_BACKEND / HUMANI_PREMIUM_MODEL), runs one
    `step()`, then restores the session's normal adapter — even if step raises.
    """

    def _dispatch_premium(self, s, line, env):
        """Dispatch `line` under a scoped env, capturing what step() saw and
        the adapter identity at call time. Returns (observed_adapter, prompt)."""
        observed: dict = {}

        def fake_step(prompt: str) -> str:
            observed["adapter"] = s.loop.adapter
            observed["prompt"] = prompt
            return "ok"

        with mock.patch.dict("os.environ", env, clear=False), \
             mock.patch.object(s.loop, "step", side_effect=fake_step), \
             mock.patch("sys.stdout", io.StringIO()):
            app_mod.dispatch_repl_command(s, line)
        return observed

    def test_double_bang_strips_prefix_and_swaps_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            s = _state(Path(tmp))  # session on backend=mock, model=mock-1
            original = s.loop.adapter
            observed = self._dispatch_premium(
                s, "!!fix the auth bug",
                env={"HUMANI_PREMIUM_BACKEND": "mock", "HUMANI_PREMIUM_MODEL": "premium-mock"},
            )
            # Prefix stripped, prompt reached step().
            self.assertEqual(observed["prompt"], "fix the auth bug")
            # During step(), the adapter was NOT the session's original.
            self.assertIsNot(observed["adapter"], original)
            self.assertEqual(observed["adapter"].name, "premium-mock")
            # After step(), the session's normal adapter is restored.
            self.assertIs(s.loop.adapter, original)

    def test_adapter_restored_when_step_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            s = _state(Path(tmp))
            original = s.loop.adapter
            with mock.patch.dict(
                "os.environ",
                {"HUMANI_PREMIUM_BACKEND": "mock", "HUMANI_PREMIUM_MODEL": "premium-mock"},
                clear=False,
            ), mock.patch.object(s.loop, "step", side_effect=RuntimeError("boom")), \
               mock.patch("sys.stdout", io.StringIO()):
                app_mod.dispatch_repl_command(s, "!!this will fail")
            self.assertIs(s.loop.adapter, original)

class ApproverPausesPollerAroundInput(unittest.TestCase):
    """Regression: on a TTY, letting the Ctrl-B poller keep running during the
    approval prompt made `input()` and the poller race for stdin bytes. The
    approver must pause an attached poller for the duration of its `input()`."""

    def _make_state_with_fake_poller(self, tmp: Path, record: list[str]):
        # Build an ordinary state (auto_approve=True so no approver yet),
        # then install a FakePoller whose `paused()` records enter/exit.
        state = _state(tmp)

        class FakePoller:
            def paused(self):
                import contextlib as _c
                @_c.contextmanager
                def _cm():
                    record.append("enter")
                    try:
                        yield
                    finally:
                        record.append("exit")
                return _cm()

        state.poller = FakePoller()
        return state

    def test_approver_pauses_an_attached_poller_around_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            record: list[str] = []
            state = self._make_state_with_fake_poller(Path(tmp), record)
            approver = app_mod.make_approver(state)
            # Patch the keyread helper rather than builtins.input: under a
            # real TTY the approver uses raw cbreak os.read(), not input().
            with mock.patch.object(app_mod, "_read_approval_key", return_value="y"):
                self.assertTrue(approver("ls -la"))
            self.assertEqual(record, ["enter", "exit"])

if __name__ == "__main__":
    unittest.main()
