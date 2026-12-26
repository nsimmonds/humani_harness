from __future__ import annotations

import atexit
import os
import sys
from pathlib import Path
from typing import Callable


def _default_history_path() -> Path:
    env = os.environ.get("HUMANI_HISTFILE")
    if env:
        return Path(env).expanduser()
    return Path.cwd() / ".humani" / "history"


def make_multiline_reader() -> tuple[Callable[[str], str], Path] | None:
    """Build a multiline editor for a terminal, leaving piped input alone."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()) or os.environ.get("TERM") == "dumb":
        return None
    try:
        from prompt_toolkit import ANSI, PromptSession
        from prompt_toolkit.history import FileHistory
        from prompt_toolkit.key_binding import KeyBindings
    except ImportError:
        return None

    # FileHistory uses a different format from Readline. Keep both intact.
    base = _default_history_path()
    history = base.with_name(base.name + ".multiline")
    history.parent.mkdir(parents=True, exist_ok=True)

    keys = KeyBindings()

    @keys.add("enter")
    def submit(event):
        event.current_buffer.validate_and_handle()

    @keys.add("escape", "enter")
    def insert_line_break(event):
        event.current_buffer.insert_text("\n")

    session = PromptSession(multiline=True, key_bindings=keys, history=FileHistory(str(history)))

    def read(prompt: str) -> str:
        return session.prompt(ANSI(prompt))

    return read, history


def enable_line_editing(history_path: Path | None = None, max_history: int = 1000) -> Path | None:
    """Enable readline-style line editing for input() if the host supports it.

    Returns the history file path actually used, or None if readline is unavailable.
    Safe to call more than once; subsequent calls are no-ops.
    """
    try:
        import readline  # noqa: F401  (stdlib on POSIX; pyreadline3 on Windows if installed)
    except ImportError:
        return None

    if getattr(enable_line_editing, "_installed", False):
        return getattr(enable_line_editing, "_path", None)

    path = history_path or _default_history_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        readline.read_history_file(str(path))
    except FileNotFoundError:
        pass
    except OSError:
        # Corrupt or unreadable history is not fatal.
        pass

    readline.set_history_length(max_history)

    # macOS stock Python is linked against libedit, not GNU readline. The two
    # backends share a module name but use incompatible init-file syntax, and
    # libedit does not bind arrow keys to history by default. Detect and emit
    # the right dialect so up/down/left/right behave like a bash prompt.
    #
    # The canonical check `"libedit" in readline.__doc__` is unreliable
    # across Python packagings (the docstring wording has drifted): on some
    # Homebrew Python 3.14 builds on macOS the docstring does NOT mention
    # libedit, yet the module is libedit. A more robust signal is
    # `_READLINE_LIBRARY_VERSION`, which GNU readline sets to a "GNU"-prefixed
    # string and libedit sets to something containing "EditLine". Either
    # signal is enough; HUMANI_READLINE_BACKEND=libedit|readline wins over
    # both as an escape hatch when detection still misfires.
    override = os.environ.get("HUMANI_READLINE_BACKEND", "").strip().lower()
    if override in ("libedit", "readline"):
        is_libedit = override == "libedit"
    else:
        doc = (readline.__doc__ or "").lower()
        lib_ver = (getattr(readline, "_READLINE_LIBRARY_VERSION", "") or "").lower()
        is_libedit = "libedit" in doc or "editline" in lib_ver
    try:
        if is_libedit:
            # editrc syntax: `bind <key-seq> <editor-command>`
            for spec in (
                "bind -e",                      # emacs keymap
                r"bind '\e[A' ed-prev-history", # up arrow
                r"bind '\e[B' ed-next-history", # down arrow
                r"bind '\e[C' ed-next-char",    # right arrow
                r"bind '\e[D' ed-prev-char",    # left arrow
                r"bind '\eOA' ed-prev-history", # up (application-mode)
                r"bind '\eOB' ed-next-history",
                r"bind '\eOC' ed-next-char",
                r"bind '\eOD' ed-prev-char",
                "bind '^R' em-inc-search-prev", # ctrl-r reverse search
            ):
                readline.parse_and_bind(spec)
        else:
            readline.parse_and_bind("set editing-mode emacs")
    except Exception:
        pass

    def _save() -> None:
        try:
            readline.set_history_length(max_history)
            readline.write_history_file(str(path))
        except OSError:
            pass

    atexit.register(_save)
    enable_line_editing._installed = True  # type: ignore[attr-defined]
    enable_line_editing._path = path  # type: ignore[attr-defined]
    enable_line_editing._backend = "libedit" if is_libedit else "readline"  # type: ignore[attr-defined]
    return path


def backend_name() -> str | None:
    """Return 'libedit', 'readline', or None if line editing is not active."""
    return getattr(enable_line_editing, "_backend", None)


def wrap_for_readline(text: str, backend: str | None = None) -> str:
    """Return a version of `text` safe to pass to `input()` as a prompt.

    `text` may contain ANSI color escapes. Different line-editor backends
    have different (incompatible) conventions for what to do with them:

    * **GNU readline** (Linux stock Python) counts every byte in the prompt
      as a visible column unless you bracket the invisible bytes with
      `\\x01...\\x02`. We apply that bracketing here so color is preserved
      AND readline's column math stays right for history recall.

    * **libedit** (the readline-API-compatible stand-in Apple ships on
      macOS, which Homebrew Python links against) has no working
      equivalent. Neither `\\x01...\\x02` nor the symmetric `\\x01...\\x01`
      preserves color, and raw ANSI makes libedit miscount prompt width
      so up-arrow history recall leaves stale characters glued to the
      prompt. The least-bad fix is to strip the color from the prompt
      itself; color everywhere else (banner, info, replies, approvals,
      shell status) still goes through plain `print()` and is unaffected.

    * **No readline available** (dumb terminal, Windows without
      pyreadline3): strip color too -- the host can't render it anyway.

    `backend` is for tests; production call sites leave it None and we
    read the live backend via `backend_name()`.
    """
    if backend is None:
        backend = backend_name()
    if backend == "readline":
        from .ui import _ANSI_RE
        return _ANSI_RE.sub(lambda m: f"\x01{m.group(0)}\x02", text)
    # libedit or no readline: plain prompt.
    from .ui import strip_ansi
    return strip_ansi(text)
