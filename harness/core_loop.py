from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

from .adapters.base import ModelAdapter, OnEvent
from .edit_ops import EDIT_TOOL_NAME, apply_substring_edit, edit_tool_spec
from .memory_store import LayeredMemoryStore, Memory, MemoryStore, format_memory_id
from .rules_loader import RulesLoader
from .sandbox import CommandResult, CommandRunner
from .summarize import summarize_assistant_turn
from .tool_registry import model_tool, tool_menu
from .tool_result_store import ToolResultStore
from .ui import strip_ansi
from .transcript import TranscriptStore, is_memory_load_message


# `<<WORD`, `<< WORD`, `<<-WORD`, `<<'WORD'`, `<<"WORD"`, and the `<<<` (herestring)
# variant all parse as redirection operators that need an inline body. We refuse
# the shape regardless of whether the body is actually truncated -- the point
# is to make this failure mode impossible, not to catch it after the fact.
_HEREDOC_RE = re.compile(r"<<-?\s*[\"']?\w+[\"']?|<<<")


def _reject_heredoc(cmd: str) -> str | None:
    """Return a human-readable reason if `cmd` contains a heredoc/herestring,
    else None. Called before dispatching `run_command` tool calls."""
    m = _HEREDOC_RE.search(cmd)
    if m is None:
        return None
    return f"contains shell heredoc/herestring ({m.group(0)!r})"


class HarnessLoop:
    def __init__(
        self,
        repo_root: Path,
        adapter: ModelAdapter,
        transcript: TranscriptStore,
        rules_loader: RulesLoader,
        runner: CommandRunner,
        *,
        approve_command: Callable[[str], bool] | None = None,
        approve_memory_write: Callable[[str, list[str]], bool] | None = None,
        max_read_chars: int = 32_000,
        on_event: OnEvent | None = None,
        memory_store: "MemoryStore | LayeredMemoryStore | None" = None,
        tool_result_store: ToolResultStore | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.adapter = adapter
        self.transcript = transcript
        self.rules_loader = rules_loader
        self.runner = runner
        self.approve_command = approve_command
        self.approve_memory_write = approve_memory_write
        self.max_read_chars = max_read_chars
        self.on_event = on_event
        # Pass memory_store=None in tests that don't care about memory;
        # None disables all memory behavior (no hints block, no load events,
        # recall/remember tools unavailable). Production always wires it.
        self.memory_store = memory_store
        # Session-scoped K/V for full tool-result bodies. When wired, the
        # context renderer truncates tool_result content aggressively and
        # the model uses `recall_tool_result` to pull full bodies back in.
        # When None, tool_result content is passed to the model verbatim
        # (legacy behavior; useful in tests and for comparison).
        self.tool_result_store = tool_result_store
        self.touched_paths: list[Path] = []
        self.last_input_tokens: int = 0
        # Marker: have we emitted a startup memory_load yet? `step()` checks
        # this on first call. We don't do it in __init__ because the
        # transcript may already carry a prior-session load if we're
        # resuming -- which we detect by scanning events.
        self._startup_load_done: bool = self._prior_memory_load_exists()

    def switch_adapter(self, new_adapter: ModelAdapter) -> None:
        self.adapter = new_adapter

    # ---- memory helpers ---------------------------------------------------
    #
    # Memory bodies are injected into context ONLY on these three occasions:
    #   1. Startup (first step() after construction, if no prior load exists
    #      in the resumed transcript).
    #   2. Right after a compaction event is written -- the compacted
    #      checkpoint has dropped the old memory_load message, so we
    #      replace it with a fresh one so bodies are in recent context
    #      when the window reopens.
    #   3. On explicit recall() tool calls (handled in _dispatch_tool).
    #
    # The system prompt carries the hint menu (small, always-on) so recall
    # is a live option at any depth; it carries no bodies.

    def _prior_memory_load_exists(self) -> bool:
        """True if the transcript already contains a memory_load event.

        Used on construction to avoid double-loading when resuming a session.
        """
        try:
            return any(ev.kind == "memory_load" for ev in self.transcript.events())
        except Exception:
            return False

    def _emit_memory_load(self, reason: str) -> None:
        """Snapshot every live memory into a memory_load transcript event.

        No-op if the store is not wired or is empty. Provider/model carry
        the current adapter's stamp -- the load happened on behalf of
        that model's turn, which matters if we later analyze which
        model's workflows trigger which loads.
        """
        if self.memory_store is None:
            return
        mems = self.memory_store.all()
        if not mems:
            # Skip events for an empty store: zero-information noise in the
            # transcript and in the model's context. If the user adds a
            # memory mid-session, the next compaction (or /memory command)
            # will trigger a non-empty load.
            return
        self.transcript.append(
            "memory_load",
            {
                "reason": reason,
                "memories": [self._memory_to_payload(m) for m in mems],
            },
            provider=self.adapter.provider,
            model=self.adapter.name,
        )

    @staticmethod
    def _memory_to_payload(m: Memory) -> dict[str, Any]:
        # `scope` rides along for audit purposes (which store wrote this).
        # The display layer no longer uses it -- hash ids are globally
        # unique -- but keeping it in the payload means a future viewer
        # can filter/group by scope without re-deriving it.
        return {
            "id": m.id,
            "body": m.body,
            "hints": list(m.hints),
            "scope": m.scope,
        }

    def _memory_hints_block(self) -> str:
        """Render the always-on hint menu for the system prompt.

        Empty string when the store is missing or has no hints -- callers
        strip it anyway, but returning "" lets _system_prompt concat
        without conditional noise.
        """
        if self.memory_store is None:
            return ""
        hints = self.memory_store.all_hints()
        if not hints:
            return ""
        return (
            "## Memory hints\n"
            f"{', '.join(hints)}\n\n"
            "If any of these look relevant to the current task -- especially "
            "when thinking hard, retrying a failed approach, or asked to "
            "remember something -- call recall(hints=[...]) to pull the "
            "matching memories back into fresh context."
        )

    def _base_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = [
            {
                "name": "run_command",
                "description": "Execute a shell command in the workspace root.",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
            {
                "name": "read_file",
                "description": (
                    "Read a UTF-8 text file relative to the workspace root. "
                    "Optional `start_line` and `end_line` (1-indexed, inclusive) "
                    "return only that slice; without them the whole file is "
                    "returned. When a slice is requested the result is prefixed "
                    "with `[read_file <path> lines X-Y of N]` so you can tell "
                    "the range was honored."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
        ]
        if self.tool_result_store is not None:
            # Advertised only when the K/V is wired. The context renderer
            # pairs this with a truncation suffix on every >2KB tool_result
            # so the model always knows the recall path exists.
            tools.append({
                "name": "recall_tool_result",
                "description": (
                    "Fetch the full body of a prior tool_result by its "
                    "tool_call_id. Use when a tool_result in your context "
                    "was truncated and you need the full text. Put the "
                    "recalled content into a <scratchpad> so it's elided "
                    "on the next turn rather than bloating context."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {"tool_id": {"type": "string"}},
                    "required": ["tool_id"],
                },
            })
        if self.memory_store is not None:
            # Memory tools are advertised only when a store is wired.
            # The matching hint menu in the system prompt tells the model
            # when to reach for recall; remember is self-descriptive.
            tools.extend([
                {
                    "name": "remember",
                    "description": (
                        "Persist a user fact across sessions. `body` is the "
                        "full memory text; `hints` are short pointer labels "
                        "(words or phrases, lowercased) used later to recall "
                        "this memory. Omit hints for always-on facts. "
                        "`scope` picks between a per-repo store "
                        "(`.humani/memory.db` in the workspace) and the "
                        "global user store (`~/.humani/memory.db`). Default: "
                        "repo if this workspace has a repo store, else user. "
                        "Use `scope=\"user\"` for facts that cross projects "
                        "(terminal quirks, model preferences); use `scope="
                        "\"repo\"` for project-specific facts. "
                        "The user is asked to approve every write."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "body": {"type": "string"},
                            "hints": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "scope": {
                                "type": "string",
                                "enum": ["repo", "user"],
                            },
                        },
                        "required": ["body"],
                    },
                },
                {
                    "name": "recall",
                    "description": (
                        "Return the full text of saved memories whose hints "
                        "match any of the given labels. Use when the Memory "
                        "hints menu lists something relevant to the task."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "hints": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                        },
                        "required": ["hints"],
                    },
                },
            ])
        return tools

    def _system_prompt(self) -> str:
        rules_block = self.rules_loader.render_system_block(self.touched_paths)
        hints_block = self._memory_hints_block()
        sections = [
            "You are a model-agnostic local coding harness.",
            "Internal hidden reasoning traces are not persisted across turns.",
            "Use visible <scratchpad>...</scratchpad> reasoning before acting.",
            # Scratchpads get elided before the next turn (they were the model's
            # own prior reasoning; see rule #1 in AGENTS.md). The scratchpad_summary
            # tag is the durable continuity channel: it is NOT elided, so anything
            # restated inside it survives into the next turn.
            "If reasoning in your scratchpad needs to carry over to the next turn "
            "(e.g. 'currently pursuing hypothesis X because Y'), summarize it in a "
            "<scratchpad_summary>...</scratchpad_summary> tag. Scratchpads are "
            "elided between turns; scratchpad_summary tags are not.",
            "",
            rules_block,
        ]
        if hints_block:
            sections.extend(["", hints_block])
        return "\n".join(sections).strip()

    def _truncate_read(self, text: str, rel: Path) -> str:
        if len(text) <= self.max_read_chars:
            return text
        head = self.max_read_chars // 2
        tail = self.max_read_chars - head
        omitted = len(text) - self.max_read_chars
        return (
            f"{text[:head]}\n\n... [{omitted} chars truncated in {rel}] ...\n\n{text[-tail:]}"
        )

    def run_user_shell(self, command: str) -> CommandResult:
        """Run a command the user typed with `!` (no approval: the user typed it).

        Logged as a `shell` event so it is auditable and visible to the model next turn.
        """
        res = self.runner.run(command)
        self.transcript.append(
            "shell",
            {
                "command": command,
                "exit_code": res.exit_code,
                "stdout": res.stdout,
                "stderr": res.stderr,
                "timed_out": res.timed_out,
                "truncated": res.truncated,
            },
        )
        return res

    def _append_tool_result(
        self, call_id: str, name: str, content: str, is_error: bool
    ) -> None:
        self.transcript.append(
            "tool_result",
            {
                "tool_call_id": call_id,
                "name": name,
                "content": content,
                "is_error": is_error,
            },
            provider=self.adapter.provider,
            model=self.adapter.name,
        )
        # Mirror the full body into the K/V store so `recall_tool_result`
        # can fetch it later. Best-effort: a store failure here must not
        # break the loop (the JSONL still has the full content).
        if self.tool_result_store is not None:
            try:
                self.tool_result_store.put(call_id, name, content, is_error)
            except Exception:
                pass

    def _dispatch_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        source_event_id: str | None = None,
    ) -> tuple[str, bool]:
        if name == EDIT_TOOL_NAME:
            outcome = apply_substring_edit(arguments, self.repo_root)
            self.touched_paths.append(outcome.path)
            self.transcript.append(
                "edit",
                {
                    "path": str(outcome.path),
                    "applied": outcome.applied,
                    "match_mode": outcome.match_mode,
                    "unified_diff": outcome.unified_diff,
                    "error": outcome.error,
                },
                provider=self.adapter.provider,
                model=self.adapter.name,
            )
            if outcome.applied:
                return f"Applied ({outcome.match_mode}):\n{outcome.unified_diff}", False
            return f"Edit failed ({outcome.match_mode}): {outcome.error}", True

        if name == "read_file":
            rel = Path(arguments["path"])
            target = (self.repo_root / rel).resolve()
            if target != self.repo_root and self.repo_root not in target.parents:
                return f"Path escapes workspace root: {rel}", True
            if not target.is_file():
                return f"File not found: {rel}", True
            self.touched_paths.append(target)
            content = target.read_text(encoding="utf-8")
            start = arguments.get("start_line")
            end = arguments.get("end_line")
            if start is not None or end is not None:
                lines = content.splitlines(keepends=True)
                total = len(lines)
                # 1-indexed, inclusive; clamp into range so a nonsense argument
                # returns an empty slice with a clear header instead of an error.
                s = max(1, int(start) if start is not None else 1)
                e = min(total, int(end) if end is not None else total)
                sliced = "".join(lines[s - 1 : e]) if s <= e else ""
                # The header is the whole point: it tells the model the range
                # was honored and what it got back, so a 2KB-truncated preview
                # downstream can't be mistaken for "the tool ignored my range."
                header = f"[read_file {rel} lines {s}-{e} of {total}]\n"
                return self._truncate_read(header + sliced, rel), False
            return self._truncate_read(content, rel), False

        if name == "run_command":
            cmd = arguments["command"]
            # Heredocs in model-generated commands are a known footgun:
            # if the model's tool-call argument gets truncated mid-stream
            # (output-cap, serialization quirk, adapter bug), the here-doc
            # body loses its closing sentinel and the shell either hangs
            # waiting for EOF or runs a half-written payload. The resulting
            # damage is silent -- the transcript keeps advancing while the
            # workspace file is left in a mangled state. Refuse the shape
            # entirely and steer the model toward edit_file.
            heredoc_reason = _reject_heredoc(cmd)
            if heredoc_reason is not None:
                return (
                    f"run_command refused: {heredoc_reason}. "
                    "Use edit_file for file writes; heredocs in tool calls "
                    "are unsafe because truncation can leave the shell "
                    "waiting on an EOF that never arrives.",
                    True,
                )
            if self.approve_command and not self.approve_command(cmd):
                return f"Command rejected by user: {cmd}", True
            res = self.runner.run(cmd)
            content = (
                f"exit_code={res.exit_code}\n"
                f"stdout:\n{strip_ansi(res.stdout)}\n"
                f"stderr:\n{strip_ansi(res.stderr)}"
            )
            return content, res.exit_code != 0

        if name == "remember" and self.memory_store is not None:
            body = str(arguments.get("body") or "").strip()
            raw_hints = arguments.get("hints")
            if raw_hints is None:
                hints: list[str] = []
            elif not isinstance(raw_hints, list):
                # Some open-weight models emit a bare string like
                # `"hints": "python"`. Iterating that would yield per-char
                # hints silently -- be explicit about rejecting instead.
                return (
                    "remember: `hints` must be a list of strings "
                    f"(got {type(raw_hints).__name__})",
                    True,
                )
            else:
                hints = [str(h) for h in raw_hints if isinstance(h, (str, int, float))]
            if not body:
                return "remember: body is required and must be non-empty", True
            # Scope is optional and only meaningful on a LayeredMemoryStore.
            # Plain MemoryStore silently ignores it (its `remember` doesn't
            # accept the kwarg) -- surface a clear error instead of falling
            # through to a TypeError.
            raw_scope = arguments.get("scope")
            if raw_scope is not None and raw_scope not in ("repo", "user"):
                return (
                    f"remember: scope must be 'repo' or 'user' (got {raw_scope!r})",
                    True,
                )
            if self.approve_memory_write and not self.approve_memory_write(body, hints):
                return "remember: rejected by user", True
            try:
                write_kwargs: dict[str, Any] = dict(
                    source_event_id=source_event_id,
                    source_provider=self.adapter.provider,
                    source_model=self.adapter.name,
                )
                if isinstance(self.memory_store, LayeredMemoryStore):
                    write_kwargs["scope"] = raw_scope
                elif raw_scope is not None:
                    return (
                        "remember: this session has no layered memory store; "
                        "`scope` is only meaningful when a repo store exists",
                        True,
                    )
                mem = self.memory_store.remember(body, hints, **write_kwargs)
            except ValueError as exc:
                return f"remember: {exc}", True
            # Log the write for audit. source_event_id ties the memory back
            # to the specific assistant turn that issued the tool call, so
            # /reveal-style audit can connect a stored fact to the model's
            # reasoning at the time.
            self.transcript.append(
                "memory_write",
                {
                    "memory_id": mem.id,
                    "scope": mem.scope,
                    "body": mem.body,
                    "hints": list(mem.hints),
                    "source_event_id": source_event_id,
                },
                provider=self.adapter.provider,
                model=self.adapter.name,
            )
            return (
                f"Saved memory {format_memory_id(mem)} "
                f"with hints {list(mem.hints)}.",
                False,
            )

        if name == "recall" and self.memory_store is not None:
            raw_hints = arguments.get("hints")
            if raw_hints is None:
                hints = []
            elif not isinstance(raw_hints, list):
                return (
                    "recall: `hints` must be a list of strings "
                    f"(got {type(raw_hints).__name__})",
                    True,
                )
            else:
                hints = [str(h) for h in raw_hints if isinstance(h, (str, int, float))]
            if not hints:
                return "recall: hints list is required and must be non-empty", True
            mems = self.memory_store.recall(hints)
            if not mems:
                return f"No memories match hints {hints}.", False
            lines = [f"Recalled {len(mems)} memor{'y' if len(mems)==1 else 'ies'}:"]
            for m in mems:
                hint_str = f" [{', '.join(m.hints)}]" if m.hints else ""
                lines.append(f"{format_memory_id(m)}{hint_str} {m.body}")
            return "\n".join(lines), False

        if name == "recall_tool_result" and self.tool_result_store is not None:
            tool_id = str(arguments.get("tool_id") or "").strip()
            if not tool_id:
                return "recall_tool_result: tool_id is required", True
            content = self.tool_result_store.get(tool_id)
            if content is None:
                return f"recall_tool_result: no stored result for {tool_id}", True
            return content, False

        return f"Unknown tool: {name}", True

    def step(self, user_text: str, max_turns: int = 16) -> str:
        # Startup memory load: emit on the first step() of a fresh session,
        # so the model sees full memory bodies in its first turn. Skipped
        # when resuming a session that already has a prior load on disk
        # (tracked by _startup_load_done in __init__).
        if not self._startup_load_done:
            self._emit_memory_load("startup")
            self._startup_load_done = True

        self.transcript.append(
            "turn",
            {"message": {"role": "user", "content": user_text}},
        )

        truncate_tr = self.tool_result_store is not None
        for turn_idx in range(max_turns):
            messages = self.transcript.active_messages(
                target_provider=self.adapter.provider,
                truncate_tool_results=truncate_tr,
            )
            if self.adapter.should_compact(messages, self.last_input_tokens):
                # Strip any stale memory_load messages before compacting --
                # the post-compaction load (appended immediately below)
                # replaces them. Carrying them into the checkpoint would
                # leave two memory_load messages in context after rebuild.
                for_compact = [
                    m for m in messages if not is_memory_load_message(m)
                ]
                compacted = self.adapter.compact(for_compact)
                self.transcript.append(
                    "compaction",
                    {"messages": compacted},
                    provider=self.adapter.provider,
                    model=self.adapter.name,
                )
                # Post-compaction memory load: the compacted checkpoint
                # dropped the previous memory_load message. Emit a fresh
                # one so bodies are in recent context when the window
                # reopens, and rebuild `messages` so this turn sees it.
                self._emit_memory_load("compaction")
                messages = self.transcript.active_messages(
                    target_provider=self.adapter.provider,
                    truncate_tool_results=truncate_tr,
                )

            tools = self._base_tools() + [edit_tool_spec()]
            result = self.adapter.complete(
                self._system_prompt(), messages, tools, on_event=self.on_event
            )
            self.last_input_tokens = result.input_tokens

            assistant_event = self.transcript.append(
                "turn",
                {
                    "message": {
                        "role": "assistant",
                        "content": result.text,
                        "reasoning": result.reasoning,
                        "tool_calls": [tc.__dict__ for tc in result.tool_calls],
                    }
                },
                provider=self.adapter.provider,
                model=self.adapter.name,
            )

            # Eager scratchpad summarization: write `scratchpad_summary`
            # events now so the NEXT active_messages() build is instant.
            # No-op when disabled, when there's no <scratchpad>, when every
            # block is under the skip threshold, or when every block already
            # has a summary (idempotency on /reload and resume).
            try:
                summarize_assistant_turn(
                    self.transcript,
                    assistant_event.event_id,
                    result.text,
                    current_backend=self.adapter.provider,
                    current_model=self.adapter.name,
                )
            except Exception:
                # Summarization is best-effort; never let it break the loop.
                pass

            if not result.tool_calls:
                return result.text

            for tc in result.tool_calls:
                # Every tool_use MUST be followed by a tool_result on disk --
                # otherwise the next step() rebuilds a transcript the
                # Anthropic API refuses ("tool_use ids were found without
                # tool_result blocks immediately after"). Catch KI explicitly
                # so a user Ctrl-C mid-dispatch still leaves a well-formed
                # transcript before propagating.
                try:
                    output, is_error = self._dispatch_tool(
                        tc.name, tc.arguments,
                        source_event_id=assistant_event.event_id,
                    )
                except KeyboardInterrupt:
                    self._append_tool_result(
                        tc.id, tc.name, "[interrupted by user]", True
                    )
                    raise
                except Exception as exc:
                    output = (
                        f"[dispatch error: {type(exc).__name__}: {exc}]"
                    )
                    is_error = True
                self._append_tool_result(tc.id, tc.name, output, is_error)

        self.transcript.append(
            "truncated",
            {"reason": "max_turns", "max_turns": max_turns, "turns_completed": max_turns},
            provider=self.adapter.provider,
            model=self.adapter.name,
        )
        return "Reached max_turns limit."
