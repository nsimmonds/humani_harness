"""Progress formatters that render adapter `on_event` streams to the user.

Events are vendor-neutral dicts (see `harness.adapters.base.ProgressEvent`).
Formatters receive them live during a `complete()` call, print human-readable
feedback to stderr, and never touch the transcript. Thinking deltas, if the
adapter emits them, are displayed and then dropped — the model does not see
its own prior thoughts on the next turn.
"""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Any, TextIO


class NullProgress:
    """No-op formatter. Used in piped/non-TTY contexts and in tests."""

    # Caller (handle_prompt) uses this flag to decide whether it also needs
    # to print the final reply itself. False here: NullProgress shows nothing
    # live, so the caller must print the full reply at turn end.
    streams_text: bool = False

    def __call__(self, event: dict[str, Any]) -> None:  # pragma: no cover - trivial
        return None


class TextProgress:
    """Streams a terse live summary to stderr.

    Layout mimics Claude Code: a line of narration, then one `⏺ tool(...)`
    marker per tool call as the model commits to it. Partial `input_json`
    chunks are buffered until the JSON parses (so we never print half-arguments).

    `<scratchpad>...</scratchpad>` spans in the streamed text are collapsed by
    default into a one-line animated `thinking…` spinner. Set `reveal_scratch`
    (or flip it via the REPL `/reveal` command) to stream the scratchpad
    contents dimmed instead. Toggling mid-scratchpad affects only the
    remaining content — bytes already consumed as spinner frames are gone.
    """

    # Keys we promote into the inline `⏺ tool(...)` preview. Everything else is
    # summarised as "...".
    _PREVIEW_KEYS = ("path", "command", "name", "pattern", "query", "url")
    _MAX_PREVIEW_VALUE = 80
    _MAX_THINKING_LINE = 200

    _SCRATCH_OPEN = "<scratchpad>"
    _SCRATCH_CLOSE = "</scratchpad>"
    _SPINNER_FRAMES = "|/-\\"

    # Caller (handle_prompt) reads this to decide whether it must print the
    # final reply itself. TextProgress already streams `text` events to the
    # user live, so a second print would double every assistant reply.
    streams_text: bool = True

    def __init__(
        self,
        stream: TextIO | None = None,
        *,
        color: bool | None = None,
        show_thinking: bool = True,
        show_text: bool = True,
        reveal_scratch: bool = False,
    ) -> None:
        self.stream = stream or sys.stderr
        self.show_thinking = show_thinking
        self.show_text = show_text
        self.reveal_scratch = reveal_scratch
        if color is None:
            color = bool(getattr(self.stream, "isatty", lambda: False)()) and os.environ.get("NO_COLOR") is None
        self.color = color

        # Per-turn state.
        self._tool_name: dict[str, str] = {}
        self._tool_args_buf: dict[str, str] = {}
        self._tool_printed: dict[str, bool] = {}
        self._in_text = False
        self._in_thinking = False

        # Scratchpad state.
        #
        # `_match_pos` is the length of the currently-matched prefix of the
        # tag we're hunting for (OPEN when outside a scratchpad, CLOSE when
        # inside). It walks forward one character at a time. On a mismatch
        # it falls back to the longest proper border that still matches the
        # new input -- we compute this by rewinding in `_advance_match`.
        # This is just the KMP idea, specialized to one fixed string at a
        # time. The FSM never looks ahead, never searches, never cares what
        # surrounds the tag (backticks, code fences, prose -- all irrelevant);
        # it reacts to exactly one byte sequence and nothing else.
        self._match_pos = 0
        self._match_buf: list[str] = []  # held chars while match is in progress
        self._in_scratch = False
        self._spinner_idx = 0
        self._spinner_active = False  # a spinner line is currently displayed
        # Buffer scratchpad content while collapsed so we can reveal it if
        # the model never emits a close tag (common with some open-weight
        # models that wrap entire replies in <scratchpad>). Capped so a
        # pathological run doesn't hold megabytes.
        self._scratch_buf: list[str] = []
        self._scratch_buf_len = 0
        self._SCRATCH_BUF_MAX = 64_000

    # ---- Reveal toggle --------------------------------------------------

    def toggle_reveal_scratch(self) -> None:
        """Flip the reveal flag. If we're flipping ON mid-scratchpad, flush
        whatever has been buffered while collapsed so the user sees the
        prior thinking too, not just subsequent stream. Buffer clears after
        the flush -- content already shown shouldn't repeat on another toggle.

        Caller is responsible for displaying a human-visible ack; this
        method handles the content reveal itself.
        """
        going_on = not self.reveal_scratch
        self.reveal_scratch = going_on
        if going_on and self._in_scratch and self._scratch_buf:
            if self._spinner_active:
                self._clear_spinner_line()
            buffered = "".join(self._scratch_buf)
            self._stream_dimmed_scratch(buffered)
            self._scratch_buf.clear()
            self._scratch_buf_len = 0

    def announce(self, message: str) -> None:
        """Safely write a mid-stream status line to the progress stream.

        Clears any active spinner line first so the message isn't mashed onto
        it, and dims the text to distinguish it from model output. Used by
        the Ctrl-B handler to acknowledge a reveal-toggle without waiting for
        the current turn to finish.
        """
        if self._spinner_active:
            self._clear_spinner_line()
        self._write(self._dim(f"\n{message}\n"))

    # ---- ANSI helpers ---------------------------------------------------

    def _dim(self, s: str) -> str:
        return f"\x1b[2m{s}\x1b[0m" if self.color else s

    def _cyan(self, s: str) -> str:
        return f"\x1b[36m{s}\x1b[0m" if self.color else s

    def _write(self, s: str) -> None:
        self.stream.write(s)
        try:
            self.stream.flush()
        except Exception:
            pass

    # ---- Dispatch -------------------------------------------------------

    def __call__(self, event: dict[str, Any]) -> None:
        kind = event.get("kind")
        handler = getattr(self, f"_on_{kind}", None)
        if handler is not None:
            handler(event)

    def _close_inline_streams(self) -> None:
        """Terminate any in-progress text, thinking, or spinner line."""
        if self._spinner_active:
            self._clear_spinner_line()
        if self._in_text or self._in_thinking:
            self._write("\n")
            self._in_text = False
            self._in_thinking = False

    # ---- Handlers -------------------------------------------------------

    def _on_premium(self, event: dict[str, Any]) -> None:
        """Display the one-shot premium swap when `!!` is used at the REPL."""
        model = event.get("model") or "?"
        provider = event.get("provider") or "?"
        self._write(self._dim(f"→ premium: {provider}/{model}\n"))

    def _on_downgrade(self, event: dict[str, Any]) -> None:
        """Display the one-shot downgrade swap when `??` is used at the REPL."""
        model = event.get("model") or "?"
        provider = event.get("provider") or "?"
        self._write(self._dim(f"→ downgrade: {provider}/{model}\n"))

    def _on_turn_start(self, event: dict[str, Any]) -> None:
        self._tool_name.clear()
        self._tool_args_buf.clear()
        self._tool_printed.clear()
        self._in_text = False
        self._in_thinking = False
        self._match_pos = 0
        self._match_buf.clear()
        self._in_scratch = False
        self._spinner_active = False
        self._scratch_buf.clear()
        self._scratch_buf_len = 0

    def _on_text(self, event: dict[str, Any]) -> None:
        if not self.show_text:
            return
        delta = event.get("delta", "")
        if not delta:
            return
        self._feed_text(delta)

    # ---- Scratchpad state machine --------------------------------------
    #
    # Character-by-character FSM. Each incoming character either:
    #   - advances our match into the current target tag (OPEN or CLOSE),
    #   - completes the target tag (transition in/out of scratch), or
    #   - fails the match, at which point any partially-matched characters
    #     are flushed as ordinary content and we start over.
    #
    # The FSM has no notion of surrounding context (backticks, code fences,
    # prose, nesting). It reacts to exactly one byte sequence at a time and
    # nothing else. This is the point: the model cannot induce harness state
    # changes except by emitting that exact sequence contiguously.

    def _feed_text(self, delta: str) -> None:
        for ch in delta:
            self._feed_char(ch)

    def _current_target(self) -> str:
        return self._SCRATCH_CLOSE if self._in_scratch else self._SCRATCH_OPEN

    def _emit_current(self, text: str) -> None:
        """Dispatch content to either normal or scratch output depending on
        which side of a tag the FSM currently sits on."""
        if not text:
            return
        if self._in_scratch:
            self._emit_scratch_content(text)
        else:
            self._emit_normal(text)

    def _feed_char(self, ch: str) -> None:
        target = self._current_target()
        # Fast path: no match in progress and this char doesn't start one.
        if self._match_pos == 0 and ch != target[0]:
            self._emit_current(ch)
            return

        # Char extends the current partial match.
        if ch == target[self._match_pos]:
            self._match_buf.append(ch)
            self._match_pos += 1
            if self._match_pos == len(target):
                # Full tag matched. Discard the held buffer (it's the tag
                # itself, not content) and flip state.
                self._match_buf.clear()
                self._match_pos = 0
                if self._in_scratch:
                    self._exit_scratch()
                else:
                    self._enter_scratch()
            return

        # Mismatch. The characters we held were a false alarm -- they belong
        # in the output as-is. Flush them, then retry this character from a
        # clean state (it might itself start a new match, e.g. the "<" in
        # "<<scratchpad>").
        held = "".join(self._match_buf)
        self._match_buf.clear()
        self._match_pos = 0
        self._emit_current(held)
        # Retry: the current char may begin a fresh match.
        if ch == target[0]:
            self._match_buf.append(ch)
            self._match_pos = 1
        else:
            self._emit_current(ch)

    def _flush_pending_match(self) -> None:
        """Emit any in-progress partial match as ordinary content.

        Called at turn boundaries so a partial tag held across the end of a
        stream (e.g. model stopped after emitting "</scratch") doesn't get
        silently dropped.
        """
        if not self._match_buf:
            return
        held = "".join(self._match_buf)
        self._match_buf.clear()
        self._match_pos = 0
        self._emit_current(held)

    def _emit_normal(self, text: str) -> None:
        if not text:
            return
        if self._in_thinking:
            self._write("\n")
            self._in_thinking = False
        if not self._in_text:
            self._in_text = True
        self._write(text)

    def _enter_scratch(self) -> None:
        # Close any inline normal-text line so the spinner sits on its own row.
        if self._in_text:
            self._write("\n")
            self._in_text = False
        if self._in_thinking:
            self._write("\n")
            self._in_thinking = False
        self._in_scratch = True
        if not self.reveal_scratch:
            self._draw_spinner()

    def _exit_scratch(self) -> None:
        if self._spinner_active:
            self._clear_spinner_line()
        if self.reveal_scratch and self._in_thinking:
            # Terminate the dimmed reveal line.
            self._write("\n")
            self._in_thinking = False
        self._in_scratch = False
        # Close tag seen — discard the fallback buffer.
        self._scratch_buf.clear()
        self._scratch_buf_len = 0

    def _stream_dimmed_scratch(self, text: str) -> None:
        """Emit scratchpad text dimmed, line-by-line, prefixed with `· ` per
        line. Shared by live reveal-mode streaming, the toggle-on flush, and
        the turn_end unclosed-tag reveal, so they render consistently."""
        if not text:
            return
        if self._spinner_active:
            self._clear_spinner_line()
        for line in text.splitlines(keepends=True):
            if not self._in_thinking:
                self._write(self._dim("· "))
                self._in_thinking = True
            trimmed = line if len(line) <= self._MAX_THINKING_LINE else line[: self._MAX_THINKING_LINE] + "…\n"
            self._write(self._dim(trimmed.rstrip("\n")))
            if trimmed.endswith("\n"):
                self._write("\n")
                self._in_thinking = False

    def _emit_scratch_content(self, text: str) -> None:
        """Called with a chunk of scratchpad body (between open/close tags)."""
        if not text:
            return
        if self.reveal_scratch:
            self._stream_dimmed_scratch(text)
        else:
            # Collapsed mode: advance the spinner AND buffer the content.
            # The buffer is the fallback for "model never closes the tag" --
            # on turn_end we reveal what we would have otherwise hidden,
            # so the user is never left staring at a spinner with no output.
            if self._scratch_buf_len < self._SCRATCH_BUF_MAX:
                room = self._SCRATCH_BUF_MAX - self._scratch_buf_len
                chunk = text if len(text) <= room else text[:room]
                self._scratch_buf.append(chunk)
                self._scratch_buf_len += len(chunk)
            self._draw_spinner()

    def _draw_spinner(self) -> None:
        frame = self._SPINNER_FRAMES[self._spinner_idx % len(self._SPINNER_FRAMES)]
        self._spinner_idx += 1
        body = f"{frame} thinking… (ctrl-b to show)"
        # `\r` overwrites the same line on each advance; no newline until exit.
        self._write(f"\r{self._dim(body)}")
        self._spinner_active = True

    def _clear_spinner_line(self) -> None:
        # `\r` + ANSI "erase in line" (`\x1b[2K`) — single-shot, width-agnostic
        # erase of the current line. Falls back to a space overwrite when
        # color/ANSI is disabled, since we can't assume escapes are honored.
        if self.color:
            self._write("\r\x1b[2K")
        else:
            # Width covers the longest spinner line we draw; adjust if the
            # body in _draw_spinner grows.
            self._write("\r" + " " * 40 + "\r")
        self._spinner_active = False

    def _on_thinking(self, event: dict[str, Any]) -> None:
        if not self.show_thinking:
            return
        delta = event.get("delta", "")
        if not delta:
            return
        if self._in_text:
            self._write("\n")
            self._in_text = False
        for line in delta.splitlines(keepends=True):
            if not self._in_thinking:
                self._write(self._dim("· "))
                self._in_thinking = True
            trimmed = line if len(line) <= self._MAX_THINKING_LINE else line[: self._MAX_THINKING_LINE] + "…\n"
            self._write(self._dim(trimmed.rstrip("\n")))
            if trimmed.endswith("\n"):
                self._write("\n")
                self._in_thinking = False

    def _on_tool_start(self, event: dict[str, Any]) -> None:
        self._close_inline_streams()
        tid = event.get("id", "")
        name = event.get("name", "?")
        self._tool_name[tid] = name
        self._tool_args_buf[tid] = ""
        self._tool_printed[tid] = False

    def _on_tool_args_delta(self, event: dict[str, Any]) -> None:
        tid = event.get("id", "")
        chunk = event.get("json", "")
        if not chunk:
            return
        buf = self._tool_args_buf.get(tid, "") + chunk
        self._tool_args_buf[tid] = buf
        self._maybe_print_tool(tid)

    def _on_tool_end(self, event: dict[str, Any]) -> None:
        tid = event.get("id", "")
        # Final attempt: force-print even if args never parsed (shows name only).
        self._maybe_print_tool(tid, force=True)

    def _on_turn_end(self, event: dict[str, Any]) -> None:
        # Any characters held mid-match at end of stream were a partial tag
        # that never completed -- flush them as content so nothing is lost.
        self._flush_pending_match()
        # If the model opened <scratchpad> and never closed it, reveal what
        # we would have otherwise hidden. Common with Qwen-class models that
        # wrap entire replies in <scratchpad>; without this the user sees a
        # spinner and nothing else.
        if self._in_scratch and self._scratch_buf:
            if self._spinner_active:
                self._clear_spinner_line()
            self._write(self._dim(
                "(scratchpad did not close; revealing buffered content)\n"
            ))
            buffered = "".join(self._scratch_buf)
            self._stream_dimmed_scratch(buffered)
            self._scratch_buf.clear()
            self._scratch_buf_len = 0
            self._in_scratch = False
        follows_reply = self._in_text
        self._close_inline_streams()
        stop = event.get("stop_reason") or ""
        tokens_in = event.get("input_tokens") or 0
        tokens_out = event.get("output_tokens") or 0
        if tokens_in or tokens_out or stop:
            if follows_reply:
                self._write("\n")
            summary = f"[turn end{(' · ' + stop) if stop else ''} · in={tokens_in} out={tokens_out}]\n"
            self._write(self._dim(summary))

    # ---- Tool arg rendering --------------------------------------------

    def _maybe_print_tool(self, tid: str, *, force: bool = False) -> None:
        if self._tool_printed.get(tid):
            return
        buf = self._tool_args_buf.get(tid, "")
        parsed: Any = None
        if buf:
            try:
                parsed = json.loads(buf)
            except Exception:
                if not force:
                    return
        if parsed is None and not force:
            return
        name = self._tool_name.get(tid, "?")
        preview = self._format_args(parsed if isinstance(parsed, dict) else {})
        # One bright line per tool call: `⏺ name(args)`. Colored marker + name
        # so it stands out against streamed narration and thinking lines.
        self._write(f"{self._cyan('⏺')} {self._cyan(name)}({preview})\n")
        self._tool_printed[tid] = True

    def _format_args(self, args: dict[str, Any]) -> str:
        if not args:
            return ""
        chosen: list[str] = []
        for key in self._PREVIEW_KEYS:
            if key in args:
                chosen.append(f"{key}={self._format_value(args[key])}")
        if not chosen:
            # Fallback: show the first key.
            first_key = next(iter(args))
            chosen.append(f"{first_key}={self._format_value(args[first_key])}")
        extras = [k for k in args if k not in self._PREVIEW_KEYS and f"{k}=" not in chosen[0]]
        if extras:
            chosen.append(f"+{len(extras)} more")
        return ", ".join(chosen)

    def _format_value(self, value: Any) -> str:
        if isinstance(value, str):
            v = value
            if len(v) > self._MAX_PREVIEW_VALUE:
                v = v[: self._MAX_PREVIEW_VALUE - 1] + "…"
            # Collapse whitespace for single-line display.
            v = re.sub(r"\s+", " ", v)
            return json.dumps(v)
        try:
            s = json.dumps(value)
        except Exception:
            s = str(value)
        if len(s) > self._MAX_PREVIEW_VALUE:
            s = s[: self._MAX_PREVIEW_VALUE - 1] + "…"
        return s


def make_progress(
    mode: str | None = None,
    *,
    stream: TextIO | None = None,
    color: bool | None = None,
) -> Any:
    """Construct a progress formatter.

    `mode` in {"none", "text", "auto"}. `auto` (the default when mode is None)
    uses TextProgress if the output stream is a TTY, otherwise NullProgress.
    `color`, if set, forces ANSI on or off; otherwise TextProgress auto-detects.

    `HUMANI_REVEAL_SCRATCH=1` makes new TextProgress instances start with
    scratchpad content streamed (useful for one-shot runs where there's no
    REPL `/reveal` command to flip the flag mid-session).
    """
    stream = stream or sys.stderr
    env_mode = os.environ.get("HUMANI_PROGRESS")
    reveal = os.environ.get("HUMANI_REVEAL_SCRATCH", "").lower() in ("1", "true", "yes")
    if mode is None:
        mode = env_mode or "auto"
    if mode == "none":
        return NullProgress()
    if mode == "text":
        return TextProgress(stream=stream, color=color, reveal_scratch=reveal)
    # auto
    is_tty = bool(getattr(stream, "isatty", lambda: False)())
    return TextProgress(stream=stream, color=color, reveal_scratch=reveal) if is_tty else NullProgress()
