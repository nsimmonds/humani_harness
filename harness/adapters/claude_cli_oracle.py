from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class OracleRunResult:
    exit_code: int
    stdout: str
    stderr: str
    elapsed_seconds: float
    timed_out: bool = False


class ClaudeCLIOracle:
    """Shells out to the unmodified `claude -p` CLI as an external eval oracle."""

    def __init__(self, cli_bin: str = "claude", timeout_seconds: int = 300) -> None:
        self.cli_bin = cli_bin
        self.timeout_seconds = timeout_seconds

    def run(
        self,
        prompt: str,
        workdir: Path,
        *,
        constraints_file: Path | None = None,
    ) -> OracleRunResult:
        full_prompt = prompt
        if constraints_file and constraints_file.is_file():
            constraints = constraints_file.read_text(encoding="utf-8").strip()
            full_prompt = f"{constraints}\n\n---\n\n{prompt}"

        cmd = [self.cli_bin, "-p", full_prompt]
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=workdir.resolve(),
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
            return OracleRunResult(
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                elapsed_seconds=round(time.monotonic() - t0, 3),
            )
        except subprocess.TimeoutExpired as exc:
            return OracleRunResult(
                exit_code=-1,
                stdout=exc.stdout if isinstance(exc.stdout, str) else "",
                stderr=exc.stderr if isinstance(exc.stderr, str) else "",
                elapsed_seconds=round(time.monotonic() - t0, 3),
                timed_out=True,
            )
