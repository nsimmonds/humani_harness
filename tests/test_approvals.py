from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from harness import app as app_mod
from harness.approvals import (
    ApprovalStore,
    Scope,
    classify,
)


def _kinds(scopes: list[Scope]) -> list[str]:
    return [s.kind for s in scopes]


def _patterns(scopes: list[Scope]) -> list[str]:
    return [s.pattern for s in scopes]


class ClassifyTest(unittest.TestCase):
    def test_composite_command_collapses_to_exact_only(self) -> None:
        # Pipes, &&, $(), >, ; must not yield command/subcommand scopes --
        # otherwise approving "ls" would approve "ls | rm -rf /".
        for cmd in (
            "ls -la | grep foo",
            "a && b",
            "echo $(date)",
            "cat > out.txt",
            "a; b",
        ):
            got = classify(cmd)
            self.assertEqual(_kinds(got), ["exact"], cmd)
            self.assertEqual(_patterns(got), [cmd], cmd)


class ApprovalStoreTest(unittest.TestCase):
    def test_command_prefix_matches_with_args_but_not_prefix_substring(self) -> None:
        # The bug class: a stored "ls" approval must match "ls -la" but
        # NOT "lsof" / "lsblk". A substring match here is a privilege-
        # escalation path the user can't see.
        store = ApprovalStore()
        store.add("ls")
        self.assertTrue(store.matches("ls"))
        self.assertTrue(store.matches("ls -la"))
        self.assertTrue(store.matches("ls -la /tmp"))
        self.assertFalse(store.matches("lsof"))
        self.assertFalse(store.matches("lsblk -r"))


class ApproverEofDeniesTest(unittest.TestCase):
    def _state(self, tmp: Path) -> app_mod.ReplState:
        return app_mod._build_repl_state(
            repo=tmp,
            session_path=tmp / "s.jsonl",
            backend="mock",
            model="mock-1",
            auto_approve=False,
            palette=app_mod.Palette.make(False),
            color_force=False,
        )

    def test_eof_denies_rather_than_silently_approving(self) -> None:
        # "Default yes on Enter" is a readability convenience; EOF (None
        # from the keyread) must NOT inherit that, or a closed stdin
        # silently approves every pending command.
        with tempfile.TemporaryDirectory() as tmp:
            state = self._state(Path(tmp))
            with mock.patch.object(app_mod, "_read_approval_key", return_value=None):
                self.assertFalse(state.approve_fn("rm -rf /"))  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
