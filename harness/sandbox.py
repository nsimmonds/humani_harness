from __future__ import annotations

import os
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CommandResult:
    command: str
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    truncated: bool = False


class CommandRunner:
    def __init__(
        self,
        cwd: Path,
        *,
        timeout_seconds: int = 120,
        max_output_chars: int = 16_000,
        force_color_env: bool = True,
    ) -> None:
        self.cwd = cwd.resolve()
        self.timeout_seconds = timeout_seconds
        self.max_output_chars = max_output_chars
        self.force_color_env = force_color_env

    def _subprocess_env(self) -> dict[str, str]:
        """Child env with color hints so well-behaved CLIs still emit ANSI to a pipe.

        We cannot create a TTY for the child without a pty (bigger change),
        but many tools (ripgrep, pip, pytest, `ls --color=auto` via alias, gh,
        anything using `colorama`/`rich`) honor these envvars.
        """
        env = dict(os.environ)
        if self.force_color_env:
            env.setdefault("FORCE_COLOR", "1")
            env.setdefault("CLICOLOR_FORCE", "1")
            env.setdefault("PY_COLORS", "1")
        return env

    def _truncate(self, text: str) -> tuple[str, bool]:
        if len(text) <= self.max_output_chars:
            return text, False
        head = self.max_output_chars // 2
        tail = self.max_output_chars - head
        marker = f"\n\n... [{len(text) - self.max_output_chars} chars truncated] ...\n\n"
        return text[:head] + marker + text[-tail:], True

    def run(self, command: str) -> CommandResult:
        return self._run(command, shell=True, display=command)

    def run_argv(self, argv: list[str]) -> CommandResult:
        return self._run(argv, shell=False, display=shlex.join(argv))

    def _run(self, command: str | list[str], *, shell: bool, display: str) -> CommandResult:
        try:
            proc = subprocess.run(
                command,
                shell=shell,
                cwd=self.cwd,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                env=self._subprocess_env(),
            )
            stdout, out_trunc = self._truncate(proc.stdout)
            stderr, err_trunc = self._truncate(proc.stderr)
            return CommandResult(
                command=display,
                exit_code=proc.returncode,
                stdout=stdout,
                stderr=stderr,
                truncated=out_trunc or err_trunc,
            )
        except subprocess.TimeoutExpired as exc:
            stdout_raw = exc.stdout if isinstance(exc.stdout, str) else ""
            stderr_raw = exc.stderr if isinstance(exc.stderr, str) else ""
            stdout, out_trunc = self._truncate(stdout_raw)
            stderr, err_trunc = self._truncate(stderr_raw)
            return CommandResult(
                command=display,
                exit_code=-1,
                stdout=stdout,
                stderr=stderr,
                timed_out=True,
                truncated=out_trunc or err_trunc,
            )
