from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from harness import app as app_mod
from harness.approvals import (
    ApprovalStore,
    Scope,
    classify,
    pick_scope,
)


def _kinds(scopes: list[Scope]) -> list[str]:
    return [s.kind for s in scopes]


def _patterns(scopes: list[Scope]) -> list[str]:
    return [s.pattern for s in scopes]


class ClassifyTest(unittest.TestCase):
    def test_full_command_with_flags_and_positional(self) -> None:
        got = classify("ls -la /tmp")
        self.assertEqual(_kinds(got), ["command", "command+flags", "exact"])
        self.assertEqual(_patterns(got), ["ls", "ls -la", "ls -la /tmp"])

    def test_bare_command_dedupes_to_one_scope(self) -> None:
        got = classify("ls")
        self.assertEqual(_kinds(got), ["command"])
        self.assertEqual(_patterns(got), ["ls"])

    def test_command_with_only_flags_dedupes_exact_level(self) -> None:
        got = classify("rg -i -n")
        # "rg -i -n" is both the command+flags and the exact, so dedupe keeps one.
        self.assertEqual(_patterns(got), ["rg", "rg -i -n"])

    def test_composite_command_collapses_to_exact_only(self) -> None:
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

    def test_option_values_stay_in_flags_level(self) -> None:
        got = classify("rg --color=always -n pattern path")
        self.assertEqual(_patterns(got), [
            "rg",
            "rg --color=always -n",
            "rg --color=always -n pattern path",
        ])

    def test_unclosed_quotes_fall_back_to_exact(self) -> None:
        got = classify('echo "unterminated')
        self.assertEqual(_kinds(got), ["exact"])

    def test_empty_command_returns_no_scopes(self) -> None:
        self.assertEqual(classify(""), [])
        self.assertEqual(classify("   "), [])

    # ---- subcommand awareness -------------------------------------------

    def test_git_log_has_a_subcommand_level_between_command_and_exact(self) -> None:
        got = classify("git log --oneline -10 main")
        self.assertEqual(
            _patterns(got),
            [
                "git",
                "git log",
                "git log --oneline -10",
                "git log --oneline -10 main",
            ],
        )
        self.assertEqual(
            _kinds(got),
            ["command", "subcommand", "command+flags", "exact"],
        )

    def test_multi_level_subcommand_each_token_adds_a_scope(self) -> None:
        got = classify("gh pr create --title hello")
        self.assertEqual(
            _patterns(got),
            [
                "gh",
                "gh pr",
                "gh pr create",
                "gh pr create --title",
                "gh pr create --title hello",
            ],
        )

    def test_sudo_wrapper_chains_subcommands(self) -> None:
        got = classify("sudo apt-get install pkg")
        # pkg is also a bare name, so it grows a further subcommand level
        # before the exact one (dedupe collapses the last pair).
        self.assertEqual(
            _patterns(got),
            [
                "sudo",
                "sudo apt-get",
                "sudo apt-get install",
                "sudo apt-get install pkg",
            ],
        )

    def test_path_positional_stops_the_subcommand_chain(self) -> None:
        # `/tmp` has a slash, so it's data, not a subcommand.
        got = classify("ls /tmp")
        self.assertEqual(_patterns(got), ["ls", "ls /tmp"])
        self.assertEqual(_kinds(got), ["command", "exact"])

    def test_dotted_name_stops_the_chain(self) -> None:
        got = classify("cat README.md")
        self.assertEqual(_patterns(got), ["cat", "cat README.md"])
        self.assertEqual(_kinds(got), ["command", "exact"])

    def test_flag_immediately_after_command_skips_subcommand_level(self) -> None:
        got = classify("rm -rf /some/path")
        self.assertEqual(
            _patterns(got), ["rm", "rm -rf", "rm -rf /some/path"]
        )
        self.assertEqual(_kinds(got), ["command", "command+flags", "exact"])


class ApprovalStoreTest(unittest.TestCase):
    def test_exact_pattern_matches_exact_command(self) -> None:
        store = ApprovalStore()
        store.add("ls -la /tmp")
        self.assertTrue(store.matches("ls -la /tmp"))
        self.assertFalse(store.matches("ls -la /tmp2"))

    def test_command_prefix_matches_with_args_but_not_prefix_substring(self) -> None:
        store = ApprovalStore()
        store.add("ls")
        self.assertTrue(store.matches("ls"))
        self.assertTrue(store.matches("ls -la"))
        self.assertTrue(store.matches("ls -la /tmp"))
        # Must not match a different command that happens to start with "ls".
        self.assertFalse(store.matches("lsof"))
        self.assertFalse(store.matches("lsblk -r"))

    def test_command_plus_flags_prefix(self) -> None:
        store = ApprovalStore()
        store.add("ls -la")
        self.assertTrue(store.matches("ls -la /tmp"))
        self.assertTrue(store.matches("ls -la"))
        # Different flag set is not implied.
        self.assertFalse(store.matches("ls -laR"))
        self.assertFalse(store.matches("ls"))

    def test_empty_command_and_empty_pattern_dont_match(self) -> None:
        store = ApprovalStore()
        store.add("")  # degenerate: should not swallow every command
        self.assertFalse(store.matches("anything"))
        self.assertFalse(store.matches(""))


class PickScopeOffTtyTest(unittest.TestCase):
    """Off-TTY must be deterministic for tests and piped runs: narrowest wins."""

    def test_off_tty_returns_narrowest_scope(self) -> None:
        scopes = classify("ls -la /tmp")
        instream = io.StringIO()  # isatty() is False
        outstream = io.StringIO()
        picked = pick_scope(scopes, instream=instream, outstream=outstream)
        self.assertIsNotNone(picked)
        assert picked is not None  # help type-checkers
        self.assertEqual(picked.pattern, "ls -la /tmp")

    def test_single_scope_off_tty_still_returns_it(self) -> None:
        # Off-TTY has no user to show a picker to; return the (only) scope.
        scopes = classify("ls")  # one scope
        picked = pick_scope(scopes, instream=io.StringIO(), outstream=io.StringIO())
        assert picked is not None
        self.assertEqual(picked.pattern, "ls")

    def test_no_scopes_returns_none(self) -> None:
        self.assertIsNone(pick_scope([], instream=io.StringIO(), outstream=io.StringIO()))


class PickerRaceGuardTest(unittest.TestCase):
    """Regression: typing `e⏎` at the approval prompt used to let the
    trailing Enter leak into the picker's first read and auto-select the
    pre-highlighted scope. The picker must drain stdin before reading."""

    def test_picker_calls_tcflush_tciflush_on_entry(self) -> None:
        # We can't drive a real TTY from a unit test, but we can assert that
        # when the picker takes the interactive path, it calls tcflush with
        # TCIFLUSH to discard any pending input before the first key read.
        import termios as real_termios

        class FakeTTYStream:
            def __init__(self): self._fd = 7
            def isatty(self): return True
            def fileno(self): return self._fd

        scopes = classify("git log --oneline main")  # 4 scopes

        # Patch termios functions the picker uses. We make tcgetattr succeed,
        # setcbreak succeed, tcflush succeed, then feed a single Enter so
        # the picker returns promptly without blocking.
        with mock.patch("os.read", return_value=b"\r"), \
             mock.patch("termios.tcgetattr", return_value=object()), \
             mock.patch("termios.tcsetattr"), \
             mock.patch("termios.tcflush") as flush, \
             mock.patch("tty.setcbreak"):
            picked = pick_scope(
                scopes,
                instream=FakeTTYStream(),
                outstream=io.StringIO(),
            )
        # The drain must happen at least once (on entry), with TCIFLUSH.
        self.assertGreaterEqual(flush.call_count, 1)
        _, kwargs = flush.call_args_list[0][0], flush.call_args_list[0][1]
        args = flush.call_args_list[0][0]
        self.assertEqual(args[1], real_termios.TCIFLUSH)
        # Enter on the pre-highlighted (narrowest) row still works as before.
        self.assertIsNotNone(picked)
        assert picked is not None
        self.assertEqual(picked.pattern, "git log --oneline main")


class ApproverWithApprovalsTest(unittest.TestCase):
    def _state(self, tmp: Path) -> app_mod.ReplState:
        # auto_approve=False so a real approver is wired; we drive it with
        # patched input() below.
        return app_mod._build_repl_state(
            repo=tmp,
            session_path=tmp / "s.jsonl",
            backend="mock",
            model="mock-1",
            auto_approve=False,
            palette=app_mod.Palette.make(False),
            color_force=False,
        )

    def test_default_yes_on_enter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = self._state(Path(tmp))
            with mock.patch("builtins.input", lambda: ""):
                self.assertTrue(state.approve_fn("rm -rf /tmp/foo"))  # type: ignore[misc]

    def test_previously_approved_pattern_auto_approves_without_prompting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = self._state(Path(tmp))
            state.approvals.add("ls")
            # If input() is called, this will blow up -- that's the assertion.
            with mock.patch("builtins.input", side_effect=AssertionError("prompted!")):
                self.assertTrue(state.approve_fn("ls -la /tmp"))  # type: ignore[misc]

    def test_edit_path_opens_picker_and_stores_chosen_pattern(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = self._state(Path(tmp))
            # First call: user hits `e`, picker returns the "any ls" scope.
            picked_scope = Scope(label="any `ls` command", pattern="ls", kind="command")
            with mock.patch("builtins.input", lambda: "e"), \
                 mock.patch("harness.approvals.pick_scope", return_value=picked_scope):
                self.assertTrue(state.approve_fn("ls -la /tmp"))  # type: ignore[misc]
            self.assertIn("ls", state.approvals.patterns)
            # A later, different `ls` invocation auto-approves without prompting.
            with mock.patch("builtins.input", side_effect=AssertionError("prompted!")):
                self.assertTrue(state.approve_fn("ls /var"))  # type: ignore[misc]

    def test_edit_cancelled_denies_this_command_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = self._state(Path(tmp))
            with mock.patch("builtins.input", lambda: "e"), \
                 mock.patch("harness.approvals.pick_scope", return_value=None):
                self.assertFalse(state.approve_fn("ls -la"))  # type: ignore[misc]
            self.assertEqual(state.approvals.patterns, set())

    def test_explicit_n_denies_without_storing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = self._state(Path(tmp))
            with mock.patch("builtins.input", lambda: "n"):
                self.assertFalse(state.approve_fn("rm -rf /"))  # type: ignore[misc]
            self.assertEqual(state.approvals.patterns, set())

    def test_eof_denies_rather_than_silently_approving(self) -> None:
        # "Default yes" means Enter. A closed stdin must NOT auto-approve.
        with tempfile.TemporaryDirectory() as tmp:
            state = self._state(Path(tmp))
            with mock.patch("builtins.input", side_effect=EOFError):
                self.assertFalse(state.approve_fn("rm -rf /"))  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
