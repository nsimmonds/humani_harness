"""Terminal colors for the REPL and ANSI stripping for model-facing output.

Vendor-neutral: no provider-specific code. The CLI and the transcript renderer
use these helpers; `harness/core_loop.py` uses `strip_ansi` on tool output so
raw escape bytes do not reach the model.
"""
from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from typing import IO

# Matches CSI (colors/cursor), OSC (title bars, hyperlinks) and a handful of
# single-char escape sequences. Enough for common CLI output; not a perfect
# ECMA-48 parser.
_ANSI_RE = re.compile(
    r"""
    \x1B
    (?:
        \[ [0-?]* [ -/]* [@-~]           # CSI ... final byte
      | \] .*? (?:\x07|\x1B\\)           # OSC ... BEL or ST
      | [@-Z\\-_]                        # single-char escapes
    )
    """,
    re.VERBOSE | re.DOTALL,
)


def strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences from `text`."""
    return _ANSI_RE.sub("", text)


def supports_color(stream: IO[str] | None = None, *, force: bool | None = None) -> bool:
    """Whether to emit ANSI color on `stream` (default sys.stdout).

    Honors `NO_COLOR` (always off) and `force` (explicit override from the CLI).
    Otherwise requires an interactive TTY and a non-dumb terminal.
    """
    if force is not None:
        return force
    if os.environ.get("NO_COLOR"):
        return False
    s = stream if stream is not None else sys.stdout
    if not hasattr(s, "isatty") or not s.isatty():
        return False
    if os.environ.get("TERM", "") == "dumb":
        return False
    return True


# 8-color ANSI codes; good enough for every terminal we care about.
_RESET = "\x1b[0m"
_CODES = {
    "bold": "\x1b[1m",
    "dim": "\x1b[2m",
    "red": "\x1b[31m",
    "green": "\x1b[32m",
    "yellow": "\x1b[33m",
    "blue": "\x1b[34m",
    "magenta": "\x1b[35m",
    "cyan": "\x1b[36m",
    "bold_cyan": "\x1b[1;36m",
    "bold_yellow": "\x1b[1;33m",
    "bold_red": "\x1b[1;31m",
}


@dataclass(frozen=True)
class Palette:
    """REPL color palette. Create via `Palette.make(enabled)`.

    Roles, not raw colors, so a theme change is one place to edit:
      prompt       — the `humani>` input prompt (bold cyan)
      banner       — startup banner lines
      info         — low-importance status (`line editing: ...`, event counts)
      reply        — the model's reply (no color: it's the main content)
      error        — errors from the harness (red)
      approval     — the `[run_command] Approve?` prompt (bold yellow)
      shell_status — `[exit N]` line after a `!` run (dim yellow)
      ok           — success confirmations (`Switched adapter`, `Forked`) (green)
    """

    _codes: dict[str, str]

    @classmethod
    def make(cls, enabled: bool) -> "Palette":
        return cls(_codes=dict(_CODES) if enabled else {})

    @property
    def enabled(self) -> bool:
        return bool(self._codes)

    def _wrap(self, role_code: str, text: str) -> str:
        if not self._codes or not role_code:
            return text
        return f"{role_code}{text}{_RESET}"

    def prompt(self, text: str) -> str:
        return self._wrap(self._codes.get("bold_cyan", ""), text)

    def banner(self, text: str) -> str:
        return self._wrap(self._codes.get("bold", ""), text)

    def info(self, text: str) -> str:
        return self._wrap(self._codes.get("dim", ""), text)

    def reply(self, text: str) -> str:
        # Reply stays uncolored so embedded ANSI from the model (rare) still renders.
        return text

    def error(self, text: str) -> str:
        return self._wrap(self._codes.get("bold_red", ""), text)

    def approval(self, text: str) -> str:
        return self._wrap(self._codes.get("bold_yellow", ""), text)

    def shell_status(self, text: str) -> str:
        return self._wrap(self._codes.get("yellow", ""), text)

    def ok(self, text: str) -> str:
        return self._wrap(self._codes.get("green", ""), text)
