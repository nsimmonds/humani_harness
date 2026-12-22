from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .adapters.base import ModelAdapter, OnEvent
from .rules_loader import RulesLoader
from .sandbox import CommandResult, CommandRunner
from .summarize import summarize_assistant_turn
from .ui import strip_ansi
from .transcript import TranscriptStore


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
        max_read_chars: int = 32_000,
        on_event: OnEvent | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.adapter = adapter
        self.transcript = transcript
        self.rules_loader = rules_loader
        self.runner = runner
        self.approve_command = approve_command
        self.max_read_chars = max_read_chars
        self.on_event = on_event
        self.touched_paths: list[Path] = []
        self.last_input_tokens: int = 0

    def switch_adapter(self, new_adapter: ModelAdapter) -> None:
        self.adapter = new_adapter

    def _base_tools(self) -> list[dict[str, Any]]:
        return [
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
                "description": "Read a UTF-8 text file relative to the workspace root.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        ]

    def _system_prompt(self) -> str:
        rules_block = self.rules_loader.render_system_block(self.touched_paths)
        return (
            "You are operating inside a model-agnostic local coding harness.\n"
            "Internal hidden reasoning traces are not persisted across turns.\n"
            "Use visible <scratchpad>...</scratchpad> reasoning before acting when helpful.\n\n"
            f"{rules_block}"
        ).strip()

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

    def _dispatch_tool(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        edit_name = self.adapter.edit_tool_spec()["name"]

        if name == edit_name:
            outcome = self.adapter.apply_edit(arguments, self.repo_root)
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
            return self._truncate_read(content, rel), False

        if name == "run_command":
            cmd = arguments["command"]
            if self.approve_command and not self.approve_command(cmd):
                return f"Command rejected by user: {cmd}", True
            res = self.runner.run(cmd)
            content = (
                f"exit_code={res.exit_code}\n"
                f"stdout:\n{strip_ansi(res.stdout)}\n"
                f"stderr:\n{strip_ansi(res.stderr)}"
            )
            return content, res.exit_code != 0

        return f"Unknown tool: {name}", True

    def step(self, user_text: str, max_turns: int = 16) -> str:
        self.transcript.append(
            "turn",
            {"message": {"role": "user", "content": user_text}},
        )

        for turn_idx in range(max_turns):
            messages = self.transcript.active_messages(target_provider=self.adapter.provider)
            if self.adapter.should_compact(messages, self.last_input_tokens):
                compacted = self.adapter.compact(messages)
                self.transcript.append(
                    "compaction",
                    {"messages": compacted},
                    provider=self.adapter.provider,
                    model=self.adapter.name,
                )
                messages = compacted

            tools = self._base_tools() + [self.adapter.edit_tool_spec()]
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
                    output, is_error = self._dispatch_tool(tc.name, tc.arguments)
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
