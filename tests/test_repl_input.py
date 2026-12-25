from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from harness import app
from harness.repl_input import make_multiline_reader


class MultilineReaderTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.stdin_isatty = self.enterContext(mock.patch.object(sys.stdin, "isatty", return_value=True))
        self.enterContext(mock.patch.object(sys.stdout, "isatty", return_value=True))
        self.enterContext(mock.patch.dict(os.environ, {
            "TERM": "xterm-256color",
            "HUMANI_HISTFILE": str(tmp / "history"),
        }))

    def read_keys(self, data: bytes) -> str:
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
            editor = make_multiline_reader()
            self.assertIsNotNone(editor)
            read, _ = editor
            # Abort rather than wait for more input if Enter stops submitting.
            pipe.send_bytes(data + b"\x03")
            return read("test> ")

    def test_iterm_shift_enter_mapping_inserts_newline_and_enter_submits(self) -> None:
        self.assertEqual(self.read_keys(b"first\x1b\x0dsecond\x0d"), "first\nsecond")

    def test_bracketed_paste_preserves_multiline_draft(self) -> None:
        self.assertEqual(
            self.read_keys(b"\x1b[200~  first\r\n\r\nsecond  \x1b[201~\r"),
            "  first\n\nsecond  ",
        )

    def test_piped_input_does_not_use_multiline_editor(self) -> None:
        self.stdin_isatty.return_value = False
        self.assertIsNone(make_multiline_reader())


class MultilineDispatchTests(unittest.TestCase):
    def test_command_prefixes_in_multiline_drafts_are_literal(self) -> None:
        state = mock.Mock()
        drafts = ("!echo this\nsecond line", "/help\nsecond line", "first line\n!echo this\n/help")
        for draft in drafts:
            with self.subTest(draft=draft), mock.patch.multiple(
                app, handle_prompt=mock.DEFAULT, handle_shell=mock.DEFAULT, handle_help=mock.DEFAULT,
            ) as handlers:
                self.assertEqual(app.dispatch_repl_command(state, draft), "continue")
                handlers["handle_prompt"].assert_called_once_with(state, draft)
                handlers["handle_shell"].assert_not_called()
                handlers["handle_help"].assert_not_called()
