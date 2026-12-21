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
