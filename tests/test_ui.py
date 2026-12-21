from __future__ import annotations

import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from harness.adapters.base import TurnResult
from harness.adapters.mock_adapter import MockAdapter
from harness.core_loop import HarnessLoop
from harness.rules_loader import RulesLoader
from harness.sandbox import CommandRunner
from harness.transcript import TranscriptStore, render_shell_event
from harness.ui import Palette, strip_ansi, supports_color


class StripAnsiTest(unittest.TestCase):
    def test_strips_csi_osc_and_single_char_escapes(self) -> None:
        colored = "\x1b[31mred\x1b[0m plain \x1b]0;title\x07done\x1bM"
        self.assertEqual(strip_ansi(colored), "red plain done")

    def test_leaves_plain_text_untouched(self) -> None:
        self.assertEqual(strip_ansi("no escapes here\n"), "no escapes here\n")


class SupportsColorTest(unittest.TestCase):
    def test_force_overrides_everything(self) -> None:
        with mock.patch.dict(os.environ, {"NO_COLOR": "1", "TERM": "dumb"}, clear=False):
            self.assertTrue(supports_color(io.StringIO(), force=True))
            self.assertFalse(supports_color(io.StringIO(), force=False))

    def test_no_color_envvar_wins_over_tty(self) -> None:
        tty = io.StringIO(); tty.isatty = lambda: True  # type: ignore[attr-defined]
        with mock.patch.dict(os.environ, {"NO_COLOR": "1"}, clear=False):
            self.assertFalse(supports_color(tty))

    def test_non_tty_defaults_off(self) -> None:
        self.assertFalse(supports_color(io.StringIO()))


class PaletteTest(unittest.TestCase):
    def test_disabled_palette_returns_text_unchanged(self) -> None:
        pal = Palette.make(enabled=False)
        self.assertFalse(pal.enabled)
        for role in ("prompt", "banner", "info", "error", "approval", "shell_status", "ok"):
            self.assertEqual(getattr(pal, role)("x"), "x")

    def test_enabled_palette_wraps_with_reset(self) -> None:
        pal = Palette.make(enabled=True)
        out = pal.prompt("humani> ")
        self.assertTrue(out.startswith("\x1b["))
        self.assertTrue(out.endswith("\x1b[0m"))
        self.assertIn("humani> ", out)


class ModelViewStripsAnsiTest(unittest.TestCase):
    def test_run_command_tool_result_has_ansi_stripped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = TranscriptStore(root / "s.jsonl", session_id="ansi")
            loop = HarnessLoop(
                repo_root=root,
                adapter=MockAdapter([TurnResult(text="ok")]),
                transcript=store,
                rules_loader=RulesLoader(root),
                runner=CommandRunner(root),
            )
            # Use printf to emit an explicit ANSI escape regardless of the host's `echo`.
            content, is_err = loop._dispatch_tool(
                "run_command",
                {"command": "printf '\\033[31mred\\033[0m\\n'"},
            )
            self.assertFalse(is_err)
            self.assertIn("red", content)
            self.assertNotIn("\x1b[", content)

    def test_shell_event_renders_without_ansi(self) -> None:
        rendered = render_shell_event({
            "command": "ls --color=always",
            "exit_code": 0,
            "stdout": "\x1b[34mdir\x1b[0m\n",
            "stderr": "",
        })
        self.assertNotIn("\x1b[", rendered)
        self.assertIn("dir", rendered)


class WrapForReadlineTest(unittest.TestCase):
    """Per-backend handling of an ANSI-colored prompt passed to input().

    GNU readline: bracket invisible bytes with \\x01...\\x02 so column
    math is right and color still renders.
    libedit: strip color -- the bracket conventions don't preserve both
    color and correct width on macOS libedit.
    No readline: strip too -- dumb terminals don't render color."""

    def _colored_prompt(self) -> str:
        from harness.ui import Palette
        return Palette.make(True).prompt("humani> ")

    def test_gnu_readline_brackets_each_ansi_run(self) -> None:
        from harness.repl_input import wrap_for_readline
        got = wrap_for_readline(self._colored_prompt(), backend="readline")
        # Every ANSI escape in the input must be surrounded by \x01...\x02,
        # and the human-visible "humani> " must survive unchanged.
        self.assertIn("\x01\x1b[1;36m\x02", got)
        self.assertIn("\x01\x1b[0m\x02", got)
        self.assertIn("humani> ", got)
        # No bare (unbracketed) ANSI escapes remain.
        import re
        stripped = re.sub(r"\x01[^\x02]*\x02", "", got)
        self.assertNotIn("\x1b", stripped)

    def test_libedit_strips_ansi_entirely(self) -> None:
        from harness.repl_input import wrap_for_readline
        got = wrap_for_readline(self._colored_prompt(), backend="libedit")
        self.assertEqual(got, "humani> ")
        self.assertNotIn("\x1b", got)
        self.assertNotIn("\x01", got)
        self.assertNotIn("\x02", got)

    def test_no_backend_strips_too(self) -> None:
        from harness.repl_input import wrap_for_readline
        got = wrap_for_readline(self._colored_prompt(), backend=None)
        # When backend_name() is None (no readline loaded) this strips.
        # In the test process line editing isn't enabled, so this is the
        # live path too.
        self.assertEqual(got, "humani> ")

    def test_plain_text_passes_through_unchanged_on_every_backend(self) -> None:
        from harness.repl_input import wrap_for_readline
        for backend in ("readline", "libedit", None):
            self.assertEqual(
                wrap_for_readline("humani> ", backend=backend),
                "humani> ",
                backend,
            )

    def test_bracketing_handles_multiple_ansi_runs(self) -> None:
        """A prompt with more than one escape run must bracket each of them
        separately -- otherwise one \\x02 at the end covers for all preceding
        \\x01 markers, which readline would miscount."""
        from harness.repl_input import wrap_for_readline
        text = "\x1b[32mA\x1b[0m-\x1b[31mB\x1b[0m"
        got = wrap_for_readline(text, backend="readline")
        # Exactly four \\x01 / \\x02 pairs: one per ANSI escape.
        self.assertEqual(got.count("\x01"), 4)
        self.assertEqual(got.count("\x02"), 4)
        self.assertIn("A", got)
        self.assertIn("B", got)
        self.assertIn("-", got)


class SandboxEnvTest(unittest.TestCase):
    def test_subprocess_env_has_color_hints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = CommandRunner(Path(tmp))
            env = runner._subprocess_env()
            self.assertEqual(env["FORCE_COLOR"], "1")
            self.assertEqual(env["CLICOLOR_FORCE"], "1")
            self.assertEqual(env["PY_COLORS"], "1")

    def test_force_color_env_can_be_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = CommandRunner(Path(tmp), force_color_env=False)
            env = runner._subprocess_env()
            self.assertNotIn("FORCE_COLOR", env.keys() - os.environ.keys())


if __name__ == "__main__":
    unittest.main()
