"""Hierarchical command approvals for the REPL.

`classify` breaks a command into user-pickable scopes (narrowest last):

    ls -la /tmp              ->  any `ls`
                                 `ls -la` with any further args
                                 ls -la /tmp

    git log --oneline main   ->  any `git`
                                 any `git log`
                                 `git log --oneline` with any further args
                                 git log --oneline main

Subcommand tokens are recognized by shape (letters/digits/hyphens); paths,
URLs, numbers and dotted names stop the chain so `ls /tmp` stays two levels.

`ApprovalStore` holds the patterns the user has approved for the session;
`matches` looks for an exact or prefix-plus-space hit so `ls` doesn't also
approve `lsof`. `pick_scope` draws an arrow-key picker on a POSIX TTY and
gracefully returns the narrowest scope off-TTY so non-interactive runs
(tests, pipes) stay deterministic.

Lives under `harness/` so it reloads with the rest of the app code.
"""
from __future__ import annotations

import os
import re
import shlex
import sys
from dataclasses import dataclass, field
from typing import IO, Optional


# Shell metacharacters that make a command composite: for these we can't
# safely slice flags off the front, so only "the whole command" is offered.
_META = re.compile(r"\|\||&&|[|&;<>`$(){}]")

# A plausible subcommand token: starts with a letter, alphanumeric + hyphens
# only. This keeps paths (`/tmp`), dotted names (`README.md`), URLs, numbers,
# and glob-ish tokens out of the subcommand chain, so `ls /tmp` stays two
# levels while `git log` / `kubectl get pods` / `sudo apt-get install` grow
# one level per subcommand token.
_SUBCOMMAND_TOKEN = re.compile(r"^[A-Za-z][A-Za-z0-9-]*$")


@dataclass(frozen=True)
class Scope:
    """One picker row: what the user sees (`label`) and what gets stored
    (`pattern`). `kind` is just for tests and logs; matching uses `pattern`."""

    label: str
    pattern: str
    kind: str  # "command" | "subcommand" | "command+flags" | "exact"


def classify(command: str) -> list[Scope]:
    """Split a command into approval scopes, widest first, narrowest last.

    A composite command (pipes, redirects, `&&`, substitutions) collapses to
    a single exact scope: splitting those into flag slices is not safe.
    """
    command = command.strip()
    if not command:
        return []
    exact = Scope(label=command, pattern=command, kind="exact")

    if _META.search(command):
        return [exact]
    try:
        tokens = shlex.split(command)
    except ValueError:
        # Unmatched quotes etc.: fall back to exact-only.
        return [exact]
    if not tokens:
        return []

    cmd = tokens[0]
    scopes: list[Scope] = [Scope(
        label=f"any `{cmd}` command",
        pattern=cmd,
        kind="command",
    )]

    # Walk subcommand tokens: contiguous non-flag tokens that look like names
    # (letters/digits/hyphens). Each one widens the stored prefix. We stop
    # at the first flag, or the first positional that looks like data
    # (anything with `/`, `.`, `=`, or a leading digit) -- `git log` grows a
    # subcommand level, `ls /tmp` does not.
    chain = [cmd]
    i = 1
    while i < len(tokens) and not tokens[i].startswith("-"):
        tok = tokens[i]
        if not _SUBCOMMAND_TOKEN.match(tok):
            break
        chain.append(tok)
        prefix = " ".join(chain)
        scopes.append(Scope(
            label=f"any `{prefix}` command",
            pattern=prefix,
            kind="subcommand",
        ))
        i += 1

    # Then contiguous flags from where the subcommand walk stopped.
    flags: list[str] = []
    while i < len(tokens) and tokens[i].startswith("-"):
        flags.append(tokens[i])
        i += 1
    if flags:
        prefix = " ".join([*chain, *flags])
        scopes.append(Scope(
            label=f"`{prefix}` with any further args",
            pattern=prefix,
            kind="command+flags",
        ))

    scopes.append(exact)

    # Dedupe by pattern while preserving order (e.g. a bare `ls` collapses
    # the "any ls" and "exact" scopes into one).
    seen: set[str] = set()
    out: list[Scope] = []
    for s in scopes:
        if s.pattern in seen:
            continue
        seen.add(s.pattern)
        out.append(s)
    return out


@dataclass
class ApprovalStore:
    """Session-scoped set of approved command patterns.

    Not persisted: a new session starts empty by design. Lives on ReplState
    so `/reload` and `/model` keep it (same state instance across both).
    """

    patterns: set[str] = field(default_factory=set)

    def add(self, pattern: str) -> None:
        self.patterns.add(pattern.strip())

    def matches(self, command: str) -> bool:
        """True if `command` is covered by any stored pattern.

        A pattern matches exactly, or as a prefix followed by a space -- so
        `ls` approves `ls -la foo` but not `lsof`.
        """
        command = command.strip()
        if not command:
            return False
        if command in self.patterns:
            return True
        for pat in self.patterns:
            if pat and command.startswith(pat + " "):
                return True
        return False


# ---- Arrow-key picker (POSIX TTY) -----------------------------------------
#
# Intentionally stdlib-only: no curses, no rich. Reads escape sequences
# directly in cbreak mode. Off-TTY (tests, pipes) returns the narrowest
# scope without prompting, which is the safest default when there's nobody
# to ask.


_UP = "\x1b[A"
_DOWN = "\x1b[B"


def pick_scope(
    scopes: list[Scope],
    *,
    palette=None,
    instream: Optional[IO[str]] = None,
    outstream: Optional[IO[str]] = None,
) -> Optional[Scope]:
    """Interactive picker. Up/down move, Enter selects, Esc/q cancels.

    `palette` may be any object with `.prompt()`, `.info()`, `.ok()` methods
    (a `harness.ui.Palette`). None means no color.
    Returns the chosen Scope, or None if cancelled.
    """
    if not scopes:
        return None

    instream = instream if instream is not None else sys.stdin
    outstream = outstream if outstream is not None else sys.stdout

    if not (hasattr(instream, "isatty") and instream.isatty()):
        # Non-interactive: narrowest scope so nothing wider leaks through.
        return scopes[-1]

    # Note: we intentionally render even when there is only one scope. A
    # single-scope auto-return made pressing `e` silently approve a command
    # with no visible picker -- not what the user expected when they asked
    # to edit permissions. Showing the row forces an explicit Enter/Esc.

    try:
        import termios
        import tty
    except ImportError:  # pragma: no cover - non-POSIX
        return scopes[-1]
    try:
        fd = instream.fileno()
        old_attrs = termios.tcgetattr(fd)
    except (AttributeError, termios.error, ValueError):
        return scopes[-1]

    def paint(role: str, text: str) -> str:
        if palette is None:
            return text
        painter = getattr(palette, role, None)
        return painter(text) if callable(painter) else text

    idx = len(scopes) - 1  # start on the narrowest (safest) scope

    def _render(first: bool) -> None:
        if not first:
            outstream.write(f"\x1b[{len(scopes)}A")  # cursor up N lines
        for i, s in enumerate(scopes):
            outstream.write("\r\x1b[K")  # clear line
            marker = "> " if i == idx else "  "
            line = f"{marker}{s.label}"
            outstream.write(paint("prompt" if i == idx else "info", line))
            outstream.write("\n")
        outstream.flush()

    try:
        tty.setcbreak(fd)
        # Drain anything that was queued between the approver's single-key
        # read and this cbreak switch. Without this, a trailing Enter from
        # someone typing `e⏎` shows up as "select current row" and the
        # picker approves the (pre-highlighted narrowest) scope with no
        # visible interaction.
        try:
            termios.tcflush(fd, termios.TCIFLUSH)
        except termios.error:  # pragma: no cover
            pass
        outstream.write(paint(
            "info",
            "Approve scope: ↑/↓ to choose, Enter to confirm, Esc to cancel.",
        ))
        outstream.write("\n")
        outstream.flush()
        _render(first=True)
        while True:
            try:
                ch = os.read(fd, 1).decode("utf-8", errors="ignore")
            except OSError:
                return None
            if not ch:
                return None
            if ch == "\x1b":
                # Could be arrow (`\x1b[X`) or bare Esc = cancel.
                import select
                has_more, _, _ = select.select([fd], [], [], 0.05)
                if not has_more:
                    return None
                os.read(fd, 1)  # `[`
                try:
                    code = os.read(fd, 1).decode("utf-8", errors="ignore")
                except OSError:
                    return None
                if code == "A":
                    idx = (idx - 1) % len(scopes)
                elif code == "B":
                    idx = (idx + 1) % len(scopes)
                _render(first=False)
            elif ch in ("\n", "\r"):
                return scopes[idx]
            elif ch in ("q", "Q", "\x03"):  # Ctrl-C treated as cancel
                return None
            # anything else: ignore (no redraw needed)
    finally:
        try:
            termios.tcsetattr(fd, termios.TCSAFLUSH, old_attrs)
        except termios.error:  # pragma: no cover
            pass
