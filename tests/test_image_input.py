from __future__ import annotations

import base64
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from harness import app, image_input
from harness.adapters.base import ToolCall, TurnResult
from harness.adapters.mock_adapter import MockAdapter
from harness.core_loop import HarnessLoop
from harness.image_input import ImageAttachment
from harness.rules_loader import RulesLoader
from harness.sandbox import CommandRunner
from harness.transcript import TranscriptStore
from harness.ui import Palette


PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aN1sAAAAASUVORK5CYII="
)


class ImageInputTests(unittest.TestCase):
    def test_repl_attaches_clipboard_or_file_and_can_clear(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sample image.png").write_bytes(PNG)
            state = SimpleNamespace(repo=root, palette=Palette.make(False), pending_image=None)
            clipboard_image = ImageAttachment("image/jpeg", b"clipboard fixture")
            with mock.patch.object(app, "read_clipboard_image", return_value=clipboard_image) as read, \
                 mock.patch.object(app, "handle_prompt") as send, redirect_stdout(io.StringIO()):
                app.dispatch_repl_command(state, "/image")
                self.assertIs(state.pending_image, clipboard_image)
                app.dispatch_repl_command(state, '/image "sample image.png"')
                self.assertIsNotNone(state.pending_image)
                self.assertEqual(state.pending_image.media_type, "image/png")
                self.assertEqual(state.pending_image.data, PNG)
                app.dispatch_repl_command(state, "/image --clear")
                self.assertIsNone(state.pending_image)
                read.assert_called_once_with()
                send.assert_not_called()

    def test_clipboard_without_image_reports_failure(self) -> None:
        state = SimpleNamespace(palette=Palette.make(False), pending_image=None)
        output = io.StringIO()
        with (
            mock.patch.object(image_input, "sys", SimpleNamespace(platform="darwin")),
            mock.patch.object(image_input, "_clipboard_output", return_value=b"") as clipboard,
            mock.patch.object(app, "handle_prompt") as send,
            redirect_stdout(output),
        ):
            app.dispatch_repl_command(state, "/image")

        clipboard.assert_called_once()
        send.assert_not_called()
        self.assertIsNone(state.pending_image)
        self.assertIn("Could not attach image: No readable clipboard image", output.getvalue())
        self.assertIn("Use /image <path>", output.getvalue())

    def test_image_is_available_for_tool_followup_only_and_not_saved(self) -> None:
        image = ImageAttachment("image/png", PNG)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "fixture.txt").write_text("fixture", encoding="utf-8")
            session = root / "session.jsonl"
            store = TranscriptStore(session, session_id="image-test")
            adapter = MockAdapter([
                TurnResult(tool_calls=[ToolCall("read", "read_file", {"path": "fixture.txt"})]),
                TurnResult(text="Image prompt complete"),
                TurnResult(text="Next prompt complete"),
            ])
            adapter.supports_images = True
            loop = HarnessLoop(
                repo_root=root, adapter=adapter, transcript=store,
                rules_loader=RulesLoader(root), runner=CommandRunner(root),
            )
            with mock.patch.object(adapter, "complete", wraps=adapter.complete) as complete:
                self.assertEqual(loop.step("Look at this", image=image), "Image prompt complete")
                self.assertEqual(loop.step("Continue"), "Next prompt complete")

            attachments = [
                [(msg["content"], msg["image"]) for msg in call.args[1] if "image" in msg]
                for call in complete.call_args_list
            ]
            self.assertEqual(attachments, [[("Look at this", image)], [("Look at this", image)], []])
            saved_prompt, = [msg for msg in store.active_messages() if msg.get("content") == "Look at this"]
            self.assertEqual(set(saved_prompt), {"role", "content", "image_attachment_id"})
            self.assertNotIn(image.base64_data, session.read_text(encoding="utf-8"))
