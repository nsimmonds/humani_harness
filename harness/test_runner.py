"""Native test runner tool: run the repo's pytest suite without a shell.

Why a native tool rather than `run_command: .venv/bin/pytest ...`:

* The console script `.venv/bin/pytest` does not put the working directory on
  `sys.path`, so when a package is also installed into site-packages (as this
  repo's `harness` is), pytest imports the *installed* copy and silently tests
  stale code. `python -m pytest` adds cwd to `sys.path`, so the repo source
  wins. Doing this in Python lets us pick the interpreter and args explicitly
  and pass `-m pytest` every time.
* Test running is read-only; it should not need shell approval or trip the
  heredoc guard. It is its own tool with structured output.

Kept dependency-free (no pytest import): we spawn `python -m pytest` in a
subprocess so a test that mutates sys.modules or crashes can't take the harness
down with it.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class PytestResult:
    command: list[str]
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    summary: str = ""


def _find_python(repo_root: Path) -> str:
    """Pick the interpreter to run tests with.

    Prefer the repo's own venv (`.venv/bin/python`) if present, since that's
    where test deps live; fall back to the interpreter running the harness.
    """
    candidates = [
        repo_root / ".venv" / "bin" / "python",
        repo_root / "venv" / "bin" / "python",
    ]
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return sys.executable


def _summarize(stdout: str) -> str:
    """Extract pytest's final summary line(s) (e.g. '3 failed, 95 passed')."""
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    for line in reversed(lines):
        if ("passed" in line or "failed" in line or "error" in line) and "==" in line:
            return line.strip("= ").strip()
    return lines[-1] if lines else ""


def run_pytest(
    repo_root: Path,
    *,
    targets: list[str] | None = None,
    extra_args: list[str] | None = None,
    timeout_seconds: int = 300,
    max_output_chars: int = 16_000,
) -> PytestResult:
    """Run pytest in `repo_root` and capture its output.

    `targets` are test files/node ids relative to the repo root; defaults to
    the whole `tests/` directory. `extra_args` are passed through verbatim
    (e.g. `-k`, `-x`, `--no-header`).
    """
    python = _find_python(repo_root)
    cmd: list[str] = [python, "-m", "pytest", "-q", "--no-header"]
    if targets:
        cmd.extend(targets)
    else:
        tests_dir = repo_root / "tests"
        cmd.append(str(tests_dir) if tests_dir.is_dir() else ".")
    if extra_args:
        cmd.extend(extra_args)

    env = dict(os.environ)
    # Make sure the repo root is importable ahead of any installed copy, the
    # same guarantee `python -m pytest` gives via cwd insertion.
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing}" if existing else str(repo_root)
    )

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        exit_code = proc.returncode
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", "replace")
        stderr = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8", "replace")
        exit_code = -1
        timed_out = True
    except Exception as exc:  # noqa: BLE001 - surface as stderr, never crash
        stdout = ""
        stderr = f"failed to launch pytest: {exc}"
        exit_code = -1
        timed_out = False

    if len(stdout) > max_output_chars:
        stdout = stdout[:max_output_chars] + "\n...[truncated]"
    if len(stderr) > max_output_chars:
        stderr = stderr[:max_output_chars] + "\n...[truncated]"

    return PytestResult(
        command=cmd,
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        timed_out=timed_out,
        summary=_summarize(stdout),
    )
