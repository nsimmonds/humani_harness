from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from harness import app as app_mod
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


class DispatcherRoutesToHandlers(unittest.TestCase):
    def test_empty_and_quit_short_circuit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            s = _state(Path(tmp))
            self.assertEqual(app_mod.dispatch_repl_command(s, ""), "continue")
            self.assertEqual(app_mod.dispatch_repl_command(s, "/quit"), "break")
            self.assertEqual(app_mod.dispatch_repl_command(s, "exit"), "break")

    def test_each_prefix_routes_to_the_matching_handler(self) -> None:
        """Replace each handler with a spy, then dispatch inputs and assert exactly one fires."""
        cases = [
            ("!ls -la", "handle_shell"),
            ("!!please fix this", "handle_prompt"),  # `!!` must beat `!` in prefix order
            ("/session", "handle_session"),
            ("/reload", "handle_reload"),
            ("/model anthropic", "handle_model_switch"),
            ("/fork abc123", "handle_fork"),
            ("/reveal", "handle_reveal"),
            ("just a plain prompt", "handle_prompt"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            s = _state(Path(tmp))
            for line, expected in cases:
                with mock.patch.multiple(
                    app_mod,
                    handle_shell=mock.DEFAULT,
                    handle_session=mock.DEFAULT,
                    handle_reload=mock.DEFAULT,
                    handle_model_switch=mock.DEFAULT,
                    handle_fork=mock.DEFAULT,
                    handle_reveal=mock.DEFAULT,
                    handle_prompt=mock.DEFAULT,
                ) as mocks:
                    app_mod.dispatch_repl_command(s, line)
                    fired = [n for n, m in mocks.items() if m.called]
                    self.assertEqual(
                        fired, [expected],
                        f"dispatch({line!r}) fired {fired}, expected [{expected!r}]",
                    )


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


class HandlerBehaviors(unittest.TestCase):
    """Smoke-test each handler with the mock adapter so we exercise their bodies."""

    def test_handle_model_switch_rejects_unknown_backend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            s = _state(Path(tmp))
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                app_mod.handle_model_switch(s, "/model bogus")
            # State unchanged, usage printed.
            self.assertEqual(s.backend, "mock")
            self.assertIn("Usage:", buf.getvalue())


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

    def test_bare_double_bang_prints_usage_and_does_not_call_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            s = _state(Path(tmp))
            buf = io.StringIO()
            with mock.patch.object(s.loop, "step") as step_mock, \
                 mock.patch("sys.stdout", buf):
                app_mod.dispatch_repl_command(s, "!!")
            step_mock.assert_not_called()
            self.assertIn("Usage:", buf.getvalue())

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
            with mock.patch("builtins.input", lambda: "y"):
                self.assertTrue(approver("ls -la"))
            self.assertEqual(record, ["enter", "exit"])

    def test_handle_prompt_publishes_poller_on_state_during_step(self) -> None:
        """Approver called mid-step must see `state.poller is not None`."""
        with tempfile.TemporaryDirectory() as tmp:
            state = _state(Path(tmp))
            seen: list[object] = []

            # Have the mock loop's step() peek at state.poller.
            orig_step = state.loop.step
            def spy_step(prompt: str, **kwargs):
                seen.append(state.poller)
                return orig_step(prompt, **kwargs)
            state.loop.step = spy_step  # type: ignore[assignment]

            app_mod.handle_prompt(state, "hi")
            self.assertEqual(len(seen), 1)
            self.assertIsInstance(seen[0], app_mod.CtrlBPoller)
            # Cleared after step returns.
            self.assertIsNone(state.poller)


if __name__ == "__main__":
    unittest.main()
