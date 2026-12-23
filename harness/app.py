"""Application-level glue: argparse, session paths, REPL loop, one-shot path.

Lives under `harness/` so edits are picked up by `/reload` (except for the
currently-executing REPL loop frame itself — see note in `run_repl`).

`cli.py` is a thin shim that only wires argv to `run(args)` here.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import threading
import uuid

try:  # POSIX terminal primitives for the single-key approval read
    import termios
    import tty
except ImportError:  # pragma: no cover - non-POSIX
    termios = None  # type: ignore[assignment]
    tty = None  # type: ignore[assignment]
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from . import reloader
from . import approvals as approvals_mod
from .adapters.claude_cli_oracle import ClaudeCLIOracle
from .core_loop import HarnessLoop
from .memory_store import MemoryStore
from .progress import make_progress
from .repl_input import backend_name, enable_line_editing, wrap_for_readline
from .rules_loader import RulesLoader
from .sandbox import CommandRunner
from .transcript import TranscriptStore, fork_transcript
from .ui import Palette, supports_color


DEFAULT_MODELS = {
    "gemini": "gemini-helium",
    "anthropic": "claude-opus-4-7",
    "openai": "gpt-5",
    "ollama": "qwen3:8b",
    "mock": "mock-1",
    "claude-cli": "claude-cli",
}


# ---- Premium (`!!` prefix) configuration ----------------------------------
#
# The REPL recognizes `!!<prompt>` as a one-shot escalation to a stronger
# model for a single `step()` call, then reverts to the session's normal
# adapter. The target is configured via environment variables so model IDs
# aren't hardcoded in the harness. If unset, `!!` falls back to the opus
# default on the anthropic backend.
#
#   HUMANI_PREMIUM_BACKEND   (optional; default: current session backend)
#   HUMANI_PREMIUM_MODEL     (optional; default: "claude-opus-4-7")


def _premium_target(current_backend: str) -> tuple[str, str]:
    backend = os.environ.get("HUMANI_PREMIUM_BACKEND") or current_backend
    model = os.environ.get("HUMANI_PREMIUM_MODEL") or "claude-opus-4-7"
    return backend, model


SESSIONS_DIR = Path(".harness_sessions")
# Memory store path: default to the module's `~/.humani/memory.db` so
# memories survive across repos and across sessions. HUMANI_MEMORY_PATH
# in the environment is honored by MemoryStore itself; passing None here
# lets _resolve_path do its job. If you want per-repo scope, set
# HUMANI_MEMORY_PATH=.harness_memory.sqlite3 (or similar) in your shell.
MEMORY_PATH: Path | None = None


# ---- Session paths --------------------------------------------------------


def latest_session_path() -> Path | None:
    candidates = [p for p in SESSIONS_DIR.glob("*.jsonl") if p.is_file()]
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def default_session_path(backend: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short = uuid.uuid4().hex[:6]
    return SESSIONS_DIR / f"{stamp}-{backend}-{short}.jsonl"


# ---- Small factories ------------------------------------------------------


def build_palette(color_force: bool | None) -> Palette:
    return Palette.make(supports_color(sys.stdout, force=color_force))


def build_progress(color_force: bool | None):
    """Progress stream goes to stderr so it doesn't pollute piped stdout."""
    return make_progress(stream=sys.stderr, color=color_force)


def _run_approval_prompt(
    state: "ReplState",
    *,
    header: str,
    on_edit=None,
) -> bool:
    """Shared [Y/n/(e)dit] prompt used by every approval kind.

    Prints `header`, reads a single key, and returns True/False. If `on_edit`
    is provided and the user chose `e`, it's called with no args and its
    return value (True/False) is used as the approval outcome -- this is
    how the shell approver opens the scope picker and the memory approver
    could later show a body-edit UI. If `on_edit` is None, `e` is treated
    as `n` (no scope concept applies).

    An attached Ctrl-B poller is paused for the whole interaction so the
    poller and the raw-mode read don't race for stdin bytes.
    """
    palette = state.palette
    prompt = palette.approval(
        "[Y/n/(e)dit permissions]: " if on_edit is not None else "[Y/n]: "
    )
    poller = state.poller
    pause_ctx = poller.paused() if poller is not None else contextlib.nullcontext()
    try:
        with pause_ctx:
            sys.stdout.write(header + "\n" + prompt)
            sys.stdout.flush()
            ans = _read_approval_key()
            if ans not in ("", None):
                sys.stdout.write("\n")
                sys.stdout.flush()
            if ans is None:
                # EOF / closed stdin: deny. A disconnected stdin must
                # never silently approve, "default yes" or not.
                return False
            if ans in ("y", "Y", "\r", "\n", ""):
                return True
            if ans in ("n", "N"):
                print(palette.info("Denied."))
                return False
            if ans in ("e", "E") and on_edit is not None:
                return bool(on_edit())
            print(palette.info(f"Unrecognized key {ans!r}; denied."))
            return False
    except (EOFError, KeyboardInterrupt):
        return False


def make_approver(state: "ReplState"):
    """Shell-command approver. Delegates the prompt to `_run_approval_prompt`
    and supplies the scope-picker as its edit handler."""

    def _approve(command: str) -> bool:
        if state.approvals.matches(command):
            return True
        palette = state.palette

        def _pick_scope() -> bool:
            scopes = approvals_mod.classify(command)
            picked = approvals_mod.pick_scope(scopes, palette=palette)
            if picked is None:
                print(palette.info("Cancelled; command not approved."))
                return False
            state.approvals.add(picked.pattern)
            print(palette.ok(
                f"Added session approval: {picked.label} "
                f"(pattern={picked.pattern!r})"
            ))
            return True

        header = palette.approval(f"[run_command] {command}")
        return _run_approval_prompt(state, header=header, on_edit=_pick_scope)

    return _approve


def make_memory_approver(state: "ReplState"):
    """Approver for `remember` tool calls. Separate callback (per spec:
    different payload shape, different risk profile than shell commands,
    and the pattern cache would be polluted by memory bodies). No `e`
    path for now -- the picker only makes sense for commands with
    sliceable scope. If we later add body-edit, slot it in as `on_edit`."""

    def _approve(body: str, hints: list[str]) -> bool:
        palette = state.palette
        hint_str = f" [{', '.join(hints)}]" if hints else ""
        header = palette.approval(f"[remember]{hint_str} {body}")
        return _run_approval_prompt(state, header=header, on_edit=None)

    return _approve


def _read_approval_key() -> str | None:
    """Read one key from stdin.

    * On a TTY, cbreak-reads a single byte; pressing Enter returns `""`.
    * Off-TTY falls back to `input()` and returns the lowercased first
      token so existing tests (and piped stdin) still work.
    * Returns None on EOF/empty read so the caller can treat Enter-as-empty
      and EOF the same way (both approve, matching "default yes").
    """
    stdin = sys.stdin
    if not (hasattr(stdin, "isatty") and stdin.isatty()):
        try:
            return input().strip().lower()[:1]
        except EOFError:
            return None
    try:
        fd = stdin.fileno()
        old_attrs = termios.tcgetattr(fd)
    except (AttributeError, termios.error, ValueError):
        try:
            return input().strip().lower()[:1]
        except EOFError:
            return None
    try:
        tty.setcbreak(fd)
        try:
            raw = os.read(fd, 1)
        except OSError:
            return None
        if not raw:
            return None
        return raw.decode("utf-8", errors="ignore")
    finally:
        try:
            termios.tcsetattr(fd, termios.TCSAFLUSH, old_attrs)
        except termios.error:  # pragma: no cover
            pass


# ---- REPL state + per-command handlers ------------------------------------
#
# The REPL is structured as (a) a thin in-frame loop that reads a line and
# delegates, and (b) module-level handler functions that implement each
# command. The loop looks up the dispatcher via `sys.modules[__name__]` on
# every iteration, so edits to any handler or the dispatcher itself are picked
# up by `/reload` on the next prompt. Only the outermost `input()`-reading
# frame in `run_repl` stays frozen between reloads.


@dataclass
class ReplState:
    repo: Path
    store: TranscriptStore
    backend: str
    model: str
    palette: Palette
    progress: Callable[[dict], None]
    approve_fn: Callable[[str], bool] | None
    loop: HarnessLoop
    # The Ctrl-B poller is live only during a model turn. Approver reads it
    # through this attribute and pauses it around `input()`.
    poller: "CtrlBPoller | None" = None
    # Session-scoped approvals granted via the `(e)dit permissions` picker.
    approvals: approvals_mod.ApprovalStore = field(
        default_factory=approvals_mod.ApprovalStore
    )


# Dispatcher return values. Strings (not enums) so a reloaded dispatcher stays
# compatible with the old loop frame's comparisons.
_CONTINUE = "continue"
_BREAK = "break"


def dispatch_repl_command(state: ReplState, line: str) -> str:
    """Route one REPL input line to a handler. Returns 'continue' or 'break'.

    Prefix-based routing is intentionally simple so a reload replaces the
    whole routing table atomically. Handlers do the actual work and are
    looked up via module attribute access — reload-aware by construction.
    """
    if not line:
        return _CONTINUE
    if line in ("/quit", "/exit", "exit", "quit"):
        return _BREAK

    _self = sys.modules[__name__]
    # `!!` must be checked before `!` — otherwise the single-bang shell path
    # eats premium-prefixed prompts and tries to run them as commands.
    if line.startswith("!!"):
        rest = line[2:].lstrip()
        if not rest:
            print(state.palette.info("Usage: !!<prompt>  (one-shot premium model)"))
        else:
            _self.handle_prompt(state, rest, premium=True)
    elif line.startswith("!"):
        _self.handle_shell(state, line[1:].strip())
    elif line == "/session":
        _self.handle_session(state)
    elif line == "/reload":
        _self.handle_reload(state)
    elif line.startswith("/model"):
        _self.handle_model_switch(state, line)
    elif line.startswith("/fork"):
        _self.handle_fork(state, line)
    elif line == "/reveal":
        _self.handle_reveal(state)
    else:
        _self.handle_prompt(state, line)
    return _CONTINUE


def handle_shell(state: ReplState, cmd: str) -> None:
    palette = state.palette
    if not cmd:
        print(palette.info(
            "Usage: !<shell command>  (runs in the workspace root; output is shared with the model)"
        ))
        return
    try:
        res = state.loop.run_user_shell(cmd)
    except Exception as exc:
        print(palette.error(f"Shell failed: {exc}"))
        return
    # `!` output is passed through unchanged so colors from the CLI
    # reach the user's terminal; only the model-facing render strips ANSI.
    if res.stdout:
        sys.stdout.write(res.stdout + ("" if res.stdout.endswith("\n") else "\n"))
        sys.stdout.flush()
    if res.stderr:
        sys.stderr.write(res.stderr + ("" if res.stderr.endswith("\n") else "\n"))
        sys.stderr.flush()
    status = "timed out" if res.timed_out else f"exit {res.exit_code}"
    tag = f"[{status}{', output truncated' if res.truncated else ''}]"
    print(palette.shell_status(tag))


def handle_session(state: ReplState) -> None:
    print(state.palette.info(
        f"session_id={state.store.session_id} path={state.store.path} "
        f"events={len(state.store.events())}"
    ))


def handle_reload(state: ReplState) -> None:
    palette = state.palette
    try:
        reloaded = reloader.reload_harness("harness")
        # Preserve the live MemoryStore across /reload. Opening a second
        # sqlite handle to the same file would work, but handing the
        # existing one through keeps any in-flight cursor state and
        # matches how the loop's other collaborators (transcript, approver)
        # are preserved.
        new_loop = reloader.rebuild_loop(
            state.repo,
            state.store.path,
            state.store.session_id,
            state.backend,
            state.model,
            approve_command=state.approve_fn,
            approve_memory_write=state.loop.approve_memory_write,
            memory_store=state.loop.memory_store,
            reload=False,
        )
        # `rebuild_loop` doesn't know about the progress formatter; reattach
        # so the user keeps seeing live updates post-reload.
        new_loop.on_event = state.progress
        state.loop = new_loop
        print(palette.ok(f"Reloaded {len(reloaded)} modules: {', '.join(reloaded)}"))
    except Exception as exc:
        print(palette.error(f"Reload failed: {exc}"))


def handle_model_switch(state: ReplState, line: str) -> None:
    palette = state.palette
    parts = line.split()
    if len(parts) < 2 or parts[1] not in ("gemini", "anthropic", "openai", "ollama", "mock"):
        print(palette.error("Usage: /model <gemini|anthropic|openai|ollama|mock> [model_name]"))
        return
    # Build the adapter first; only commit state once the build succeeds.
    # Previously state.backend/model were set before the build, so a failed
    # /model (missing SDK, bad model id, etc.) left the loop running the
    # old adapter under the wrong backend/model labels.
    target_backend = parts[1]
    target_model = parts[2] if len(parts) >= 3 else DEFAULT_MODELS[target_backend]
    try:
        new_adapter = reloader.make_adapter(target_backend, target_model)
    except Exception as exc:
        print(palette.error(f"Switch failed: {exc}"))
        return
    state.backend = target_backend
    state.model = target_model
    state.loop.switch_adapter(new_adapter)
    print(palette.ok(f"Switched adapter to {state.backend}:{state.model}"))


def handle_fork(state: ReplState, line: str) -> None:
    palette = state.palette
    parts = line.split(maxsplit=1)
    event_id = parts[1] if len(parts) == 2 else None
    try:
        dest = fork_transcript(state.store.path, up_to_event_id=event_id)
        print(palette.ok(f"Forked transcript -> {dest}"))
    except Exception as exc:
        print(palette.error(f"Fork failed: {exc}"))


_LINEBREAK_TOKEN = "///"


def handle_prompt(state: ReplState, line: str, *, premium: bool = False) -> None:
    palette = state.palette
    # User-facing multi-line convention: `///` becomes a real newline before
    # the prompt is sent to the model. Lets you type structured prompts (e.g.
    # paragraph + bullet list) at a single-line REPL without shelling out to
    # an editor or configuring Shift+Enter handling in your terminal.
    prompt = line.replace(_LINEBREAK_TOKEN, "\n")
    try:
        poller = CtrlBPoller(state.progress)
        with poller, _premium_swap(state, enabled=premium):
            state.poller = poller
            try:
                reply = state.loop.step(prompt)
            finally:
                # Clear the handle before __exit__ tears the poller down, so
                # any late approver call sees a None (and skips pausing).
                state.poller = None
        # TextProgress has already streamed the reply live; a second print
        # here would double every assistant message. NullProgress (piped /
        # non-TTY) hasn't shown anything, so we print the full reply then.
        if not getattr(state.progress, "streams_text", False):
            print("\n" + palette.reply(reply))
    except Exception as exc:
        print("\n" + palette.error(f"Error: {exc}"))


@contextlib.contextmanager
def _premium_swap(state: ReplState, *, enabled: bool):
    """For the duration of this block, swap `state.loop.adapter` to the
    premium target (from HUMANI_PREMIUM_BACKEND / HUMANI_PREMIUM_MODEL).
    No-op when `enabled` is False, when the target equals the current
    backend+model, or when adapter construction fails. The swap is
    try/finally-guarded so an exception in step() can't leave the loop
    stuck on the premium adapter."""
    if not enabled:
        yield
        return
    target_backend, target_model = _premium_target(state.backend)
    if target_backend == state.backend and target_model == state.model:
        # Already on premium — nothing to swap. Still announce so the user
        # knows the prefix was recognized.
        if hasattr(state.progress, "__call__"):
            state.progress({"kind": "premium", "provider": target_backend, "model": target_model})
        yield
        return
    try:
        premium_adapter = reloader.make_adapter(target_backend, target_model)
    except Exception as exc:
        print(state.palette.error(f"Premium swap failed to build adapter: {exc}"))
        yield
        return
    if hasattr(state.progress, "__call__"):
        state.progress({"kind": "premium", "provider": target_backend, "model": target_model})
    saved_adapter = state.loop.adapter
    state.loop.adapter = premium_adapter
    try:
        yield
    finally:
        state.loop.adapter = saved_adapter


# ---- Live Ctrl-B scratchpad toggle (POSIX TTY only) -----------------------
#
# A previous version of this used `join(timeout=0.5)` + `TCSADRAIN` which left
# zombie threads and pending stdin bytes that `input()` then ate as a phantom
# line. This version is designed around those two failures:
#
#   * Self-pipe wakeup: the poller thread `select()`s on BOTH stdin and the
#     read end of an os.pipe. Shutdown writes a byte to the pipe, so the
#     select returns instantly — join() has NO timeout.
#   * `TCSAFLUSH` on restore discards any bytes still buffered in the kernel's
#     terminal input queue, so no stale keystrokes leak into the next input().
#   * cbreak (not raw) mode keeps ISIG on, so Ctrl-C still raises
#     KeyboardInterrupt in the main thread during model streaming.
#
# Known UX cost: with cbreak + the thread consuming bytes, any keystrokes
# other than Ctrl-B typed during a model turn are silently swallowed. The
# terminal does not echo them either. This is deliberate — the alternative
# (letting them queue up in the OS buffer) is what caused the earlier bug.


class CtrlBPoller:
    """Background thread watching stdin for Ctrl-B during a model turn.

    Use as a context manager around `loop.step()`. If it is active, any
    blocking read elsewhere on stdin (notably the `[run_command]` approval
    prompt) must happen inside `with poller.paused():` -- otherwise the
    poller's `os.read(stdin_fd, 1)` and `input()` race for bytes and the
    user's answer is split between them. The earlier function form coupled
    start and stop to a single `with` block, which left no seam for that.

    No-op when stdin is not a TTY, when the progress formatter has no
    `toggle_reveal_scratch`, or when termios/tty/select aren't available.
    """

    def __init__(self, progress) -> None:
        self._progress = progress
        self._thread: threading.Thread | None = None
        self._stdin_fd: int | None = None
        self._pipe_r: int | None = None
        self._pipe_w: int | None = None
        self._old_attrs = None

    # ---- lifecycle ---------------------------------------------------------

    def __enter__(self) -> "CtrlBPoller":
        self._start()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._stop()
        return False

    def _start(self) -> None:
        if not (sys.stdin.isatty() and hasattr(self._progress, "toggle_reveal_scratch")):
            return
        try:
            import termios
            import tty
        except ImportError:  # pragma: no cover - non-POSIX
            return
        stdin_fd = sys.stdin.fileno()
        try:
            old_attrs = termios.tcgetattr(stdin_fd)
        except termios.error:  # pragma: no cover - not a real terminal
            return
        pipe_r, pipe_w = os.pipe()
        tty.setcbreak(stdin_fd)
        self._stdin_fd = stdin_fd
        self._old_attrs = old_attrs
        self._pipe_r, self._pipe_w = pipe_r, pipe_w
        self._thread = threading.Thread(target=self._poll, daemon=True, name="ctrlb-poller")
        self._thread.start()

    def _stop(self) -> None:
        if self._thread is None:
            return
        import termios
        try:
            if self._pipe_w is not None:
                os.write(self._pipe_w, b"x")
        except OSError:
            pass
        self._thread.join()  # pipe write guarantees select() returns
        self._thread = None
        if self._stdin_fd is not None and self._old_attrs is not None:
            try:
                # TCSAFLUSH discards pending input bytes so input() starts clean.
                termios.tcsetattr(self._stdin_fd, termios.TCSAFLUSH, self._old_attrs)
            except termios.error:  # pragma: no cover
                pass
        for fd in (self._pipe_r, self._pipe_w):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self._stdin_fd = self._pipe_r = self._pipe_w = None
        self._old_attrs = None

    def _poll(self) -> None:
        import select
        stdin_fd, pipe_r = self._stdin_fd, self._pipe_r
        while True:
            try:
                r, _, _ = select.select([stdin_fd, pipe_r], [], [])
            except (OSError, ValueError, InterruptedError):
                return
            if pipe_r in r:
                return  # shutdown
            if stdin_fd in r:
                try:
                    ch = os.read(stdin_fd, 1)
                except OSError:
                    return
                if ch == b"\x02":  # Ctrl-B
                    try:
                        self._progress.toggle_reveal_scratch()
                        label = "revealed" if self._progress.reveal_scratch else "collapsed"
                        if hasattr(self._progress, "announce"):
                            self._progress.announce(f"[scratchpad {label}]")
                    except Exception:
                        pass  # never let a display hiccup kill the thread

    # ---- pause/resume ------------------------------------------------------

    @contextlib.contextmanager
    def paused(self):
        """Tear the poller down for the duration, then re-arm it.

        Letting the thread keep reading one byte at a time while another part
        of the program is in `input()` is the race the previous design lost.
        Fully stopping, restoring canonical termios, and restarting afterward
        is the only way to give `input()` exclusive stdin.
        """
        if self._thread is None:
            yield
            return
        self._stop()
        try:
            yield
        finally:
            self._start()


_SCRATCH_OPEN = "<scratchpad>"
_SCRATCH_CLOSE = "</scratchpad>"


def _extract_scratchpads(text: str) -> list[str]:
    """Pull every `<scratchpad>...</scratchpad>` block out of `text`.

    An unterminated open tag yields everything after it (the model may have
    been length-cut before writing the close). Nested tags aren't expected
    and aren't handled -- we take the first close after each open.
    """
    blocks: list[str] = []
    i = 0
    while True:
        start = text.find(_SCRATCH_OPEN, i)
        if start < 0:
            break
        body_start = start + len(_SCRATCH_OPEN)
        end = text.find(_SCRATCH_CLOSE, body_start)
        if end < 0:
            blocks.append(text[body_start:])
            break
        blocks.append(text[body_start:end])
        i = end + len(_SCRATCH_CLOSE)
    return blocks


def handle_reveal(state: ReplState) -> None:
    """Dump the last assistant turn's scratchpad content from the transcript.

    `/reveal` used to flip a flag that only affected future turns, so by the
    time the user hit Enter the thinking they wanted to see was already gone
    from the progress stream. Live toggling happens via Ctrl-B during a turn;
    `/reveal` is retroactive -- shows what the model was just thinking.
    """
    palette = state.palette
    # Find the most recent assistant turn in the transcript on disk.
    events = state.store.events()
    last_text: str | None = None
    last_model: str | None = None
    for ev in reversed(events):
        if ev.kind != "turn":
            continue
        msg = ev.payload.get("message") or {}
        if msg.get("role") != "assistant":
            continue
        last_text = str(msg.get("content") or "")
        last_model = ev.model
        break
    if last_text is None:
        print(palette.info("No assistant turn yet in this session."))
        return
    blocks = _extract_scratchpads(last_text)
    if not blocks:
        print(palette.info(
            f"Last assistant turn ({last_model or '?'}) had no <scratchpad> content."
        ))
        return
    print(palette.info(
        f"--- scratchpad(s) from last turn ({last_model or '?'}) ---"
    ))
    for i, block in enumerate(blocks):
        if len(blocks) > 1:
            print(palette.info(f"[scratchpad {i + 1}/{len(blocks)}]"))
        # Strip surrounding whitespace so the block sits flush; keep internal
        # newlines. Print undecorated so it's trivially copyable.
        print(block.strip("\n"))
    print(palette.info("--- end scratchpad ---"))


def _build_repl_state(
    repo: Path,
    session_path: Path,
    backend: str,
    model: str,
    *,
    auto_approve: bool,
    palette: Palette,
    color_force: bool | None,
) -> ReplState:
    store = TranscriptStore(session_path)
    progress = build_progress(color_force)
    # The approver closes over state so it can read state.poller late; build
    # state first with approve_fn=None, then make the approver, then wire it
    # into both state and the loop. Across /reload and /model swaps the
    # ReplState instance is reused, so the approver keeps seeing the
    # current poller (and the current palette).
    approve_fn: Callable[[str], bool] | None = None
    # Memory store lives at the repo root so it survives /reload and /model,
    # and so sessions in the same workspace share one pool of user facts.
    memory_store = MemoryStore(MEMORY_PATH)
    loop = HarnessLoop(
        repo_root=repo,
        adapter=reloader.make_adapter(backend, model),
        transcript=store,
        rules_loader=RulesLoader(repo),
        runner=CommandRunner(repo),
        approve_command=approve_fn,
        on_event=progress,
        memory_store=memory_store,
    )
    state = ReplState(
        repo=repo,
        store=store,
        backend=backend,
        model=model,
        palette=palette,
        progress=progress,
        approve_fn=approve_fn,
        loop=loop,
    )
    if not auto_approve:
        state.approve_fn = make_approver(state)
        state.loop.approve_command = state.approve_fn
        # Per the user: memory writes are not gated. make_memory_approver
        # exists for sessions that want it, but we don't install it here.
    return state


def _print_repl_banner(state: ReplState, backend: str, model: str) -> None:
    palette = state.palette
    print(palette.banner(
        f"humani_harness interactive mode | backend={backend} model={model}"
    ))
    print(palette.info(f"session={state.store.path} (id={state.store.session_id})"))
    prior = len(state.store.events())
    if prior:
        print(palette.info(f"resumed: {prior} prior events in transcript"))


def run_repl(
    repo: Path,
    session_path: Path,
    backend: str,
    model: str,
    *,
    auto_approve: bool,
    palette: Palette,
    color_force: bool | None,
) -> None:
    """Interactive loop.

    The loop frame itself does not hot-swap on `/reload` — Python can't
    replace a running function's bytecode. But every meaningful decision this
    loop makes (routing, handler bodies, state construction, banner) is
    delegated to module-level callables looked up via `sys.modules[__name__]`
    each iteration, so a reload reshapes the REPL's behavior starting from
    the next prompt. Only the `input()` call and the attribute lookup for the
    dispatcher stay frozen between reloads.
    """
    state = _build_repl_state(
        repo, session_path, backend, model,
        auto_approve=auto_approve, palette=palette, color_force=color_force,
    )
    history_path = enable_line_editing()
    _print_repl_banner(state, backend, model)
    if history_path:
        print(palette.info(f"line editing: {backend_name()} | history: {history_path}"))
    print(palette.info(
        "Commands: !<shell cmd>, !!<prompt> (one-shot premium), /reload, /model <backend> [model], /fork [event_id], /reveal, /session, /quit"
    ))
    print(palette.info(
        "During a model turn, Ctrl-B toggles the scratchpad spinner ↔ reveal. "
        "Other keystrokes typed during a turn are discarded."
    ))
    print(palette.info(
        "Multi-line prompts: type `///` wherever you want a hard line break."
    ))

    _self = sys.modules[__name__]
    while True:
        try:
            # wrap_for_readline brackets or strips the ANSI color per the
            # live line-editor backend. See its docstring for why libedit
            # can't have both color-in-prompt and clean history recall.
            #
            # The blank-line spacer is printed separately (not embedded in
            # the input() prompt) because libedit counts an embedded '\n'
            # as a visible column, which throws its cursor math off by one
            # and leaves a stale character glued to the prompt on up-arrow
            # history recall.
            print()
            line = input(
                wrap_for_readline(state.palette.prompt("humani> "))
            ).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if _self.dispatch_repl_command(state, line) == _BREAK:
            break


# ---- One-shot paths -------------------------------------------------------


def run_claude_cli_oneshot(
    repo: Path, prompt: str, session_path: Path, constraints: Path
) -> None:
    store = TranscriptStore(session_path)
    oracle = ClaudeCLIOracle()
    res = oracle.run(prompt, repo, constraints_file=constraints)
    store.append(
        "external_run",
        {
            "backend": "claude-cli",
            "exit_code": res.exit_code,
            "elapsed_seconds": res.elapsed_seconds,
            "timed_out": res.timed_out,
            "stdout": res.stdout,
            "stderr": res.stderr,
        },
        provider="anthropic",
        model="claude-cli",
    )
    print(res.stdout)
    if res.stderr:
        print(f"[stderr]\n{res.stderr}")


def run_oneshot(
    repo: Path,
    prompt: str,
    session_path: Path,
    backend: str,
    model: str,
    *,
    color_force: bool | None,
) -> None:
    store = TranscriptStore(session_path)
    progress = build_progress(color_force)
    loop = HarnessLoop(
        repo_root=repo,
        adapter=reloader.make_adapter(backend, model),
        transcript=store,
        rules_loader=RulesLoader(repo),
        runner=CommandRunner(repo),
        on_event=progress,
        memory_store=MemoryStore(MEMORY_PATH),
    )
    print(loop.step(prompt))


# ---- Argparse + dispatch --------------------------------------------------


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="humani_harness — model-agnostic coding harness")
    parser.add_argument("--repo", type=Path, default=Path("."), help="Workspace root")
    session_group = parser.add_mutually_exclusive_group()
    session_group.add_argument("--session", type=Path, default=None, help="Session JSONL path (resumes if it exists)")
    session_group.add_argument(
        "--resume", action="store_true", help=f"Resume the most recently modified session in {SESSIONS_DIR}/"
    )
    parser.add_argument(
        "--backend",
        choices=("gemini", "anthropic", "openai", "ollama", "mock", "claude-cli"),
        default="anthropic",
    )
    parser.add_argument("--model", default=None, help="Model ID (defaults per backend)")
    parser.add_argument("--constraints", type=Path, default=Path("evals/constraints_v1.md"))
    parser.add_argument(
        "--interactive", "-i", action="store_true", help="Start interactive REPL mode"
    )
    parser.add_argument(
        "--yes", action="store_true", help="Auto-approve run_command calls in interactive mode"
    )
    color_group = parser.add_mutually_exclusive_group()
    color_group.add_argument("--color", action="store_true", help="Force color output (overrides TTY check and NO_COLOR)")
    color_group.add_argument("--no-color", action="store_true", help="Disable color output")
    parser.add_argument("prompt", nargs="?", default=None, help="Task prompt (omit for REPL)")
    return parser


def run(args: argparse.Namespace) -> None:
    """Dispatch a parsed argparse Namespace to REPL or one-shot path."""
    color_force: bool | None = True if args.color else (False if args.no_color else None)
    palette = build_palette(color_force)

    repo = args.repo.resolve()
    model = args.model or DEFAULT_MODELS[args.backend]
    session_path = args.session
    if args.resume:
        session_path = latest_session_path()
        if session_path is None:
            print(f"No sessions found in {SESSIONS_DIR}/ to resume.", file=sys.stderr)
            sys.exit(2)
    session_path = session_path or default_session_path(args.backend)

    if args.interactive or args.prompt is None:
        if args.backend == "claude-cli":
            print(
                "claude-cli is a single-shot oracle; pass a prompt or use --backend anthropic.",
                file=sys.stderr,
            )
            sys.exit(2)
        run_repl(
            repo,
            session_path,
            args.backend,
            model,
            auto_approve=args.yes,
            palette=palette,
            color_force=color_force,
        )
        return

    if args.backend == "claude-cli":
        run_claude_cli_oneshot(repo, args.prompt, session_path, args.constraints)
        return

    run_oneshot(
        repo,
        args.prompt,
        session_path,
        args.backend,
        model,
        color_force=color_force,
    )


def _console_main() -> None:
    """Zero-arg entry point for the `humani` console script.

    Keeps the argparse construction + dispatch together, mirroring what
    `cli.py` does, but callable without writing `python -m` or pointing at
    a file. Logic still lives in `run()` / `build_argparser()` so edits
    are picked up by `/reload`.
    """
    run(build_argparser().parse_args())
