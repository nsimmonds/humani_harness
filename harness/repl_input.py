from __future__ import annotations

import atexit
import os
from pathlib import Path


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

    path = history_path or Path(os.environ.get("HUMANI_HISTFILE", "~/.humani_harness_history")).expanduser()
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
    is_libedit = "libedit" in (readline.__doc__ or "")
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
