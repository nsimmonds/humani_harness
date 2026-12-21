from __future__ import annotations

import argparse
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import harness.reloader as reloader
from harness.adapters.claude_cli_oracle import ClaudeCLIOracle
from harness.core_loop import HarnessLoop
from harness.repl_input import backend_name, enable_line_editing
from harness.rules_loader import RulesLoader
from harness.sandbox import CommandRunner
from harness.transcript import TranscriptStore, fork_transcript
from harness.ui import Palette, supports_color

DEFAULT_MODELS = {
    "gemini": "gemini-helium",
    "anthropic": "claude-opus-4-7",
    "mock": "mock-1",
    "claude-cli": "claude-cli",
}


SESSIONS_DIR = Path(".harness_sessions")


def _latest_session_path() -> Path | None:
    candidates = [p for p in SESSIONS_DIR.glob("*.jsonl") if p.is_file()]
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def _default_session_path(backend: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short = uuid.uuid4().hex[:6]
    return SESSIONS_DIR / f"{stamp}-{backend}-{short}.jsonl"


def _make_approver(palette: Palette):
    """Build an approval callback that colors the prompt per the palette."""

    def _approve(command: str) -> bool:
        header = palette.approval(f"[run_command] {command}")
        prompt = palette.approval("Approve? [y/N]: ")
        try:
            ans = input(f"{header}\n{prompt}").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        return ans in ("y", "yes")

    return _approve


def _run_repl(
    repo: Path,
    session_path: Path,
    backend: str,
    model: str,
    auto_approve: bool,
    palette: Palette,
) -> None:
    store = TranscriptStore(session_path)
    approve_fn = None if auto_approve else _make_approver(palette)
    loop = HarnessLoop(
        repo_root=repo,
        adapter=reloader.make_adapter(backend, model),
        transcript=store,
        rules_loader=RulesLoader(repo),
        runner=CommandRunner(repo),
        approve_command=approve_fn,
    )
    history_path = enable_line_editing()
    print(palette.banner(f"humani_harness interactive mode | backend={backend} model={model}"))
    print(palette.info(f"session={session_path} (id={store.session_id})"))
    prior = len(store.events())
    if prior:
        print(palette.info(f"resumed: {prior} prior events in transcript"))
    if history_path:
        print(palette.info(f"line editing: {backend_name()} | history: {history_path}"))
    print(palette.info(
        "Commands: !<shell cmd>, /reload, /model <backend> [model], /fork [event_id], /session, /quit"
    ))

    while True:
        try:
            line = input("\n" + palette.prompt("humani> ")).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not line:
            continue
        if line in ("/quit", "/exit", "exit", "quit"):
            break
        if line.startswith("!"):
            cmd = line[1:].strip()
            if not cmd:
                print(palette.info(
                    "Usage: !<shell command>  (runs in the workspace root; output is shared with the model)"
                ))
                continue
            try:
                res = loop.run_user_shell(cmd)
            except Exception as exc:
                print(palette.error(f"Shell failed: {exc}"))
                continue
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
            continue
        if line == "/session":
            print(palette.info(
                f"session_id={store.session_id} path={store.path} events={len(store.events())}"
            ))
            continue
        if line == "/reload":
            try:
                # Call through the module object: reload_harness() reloads
                # harness.reloader in place, so attribute lookups see new code.
                reloaded = reloader.reload_harness("harness")
                loop = reloader.rebuild_loop(
                    repo,
                    store.path,
                    store.session_id,
                    backend,
                    model,
                    approve_command=approve_fn,
                    reload=False,
                )
                print(palette.ok(f"Reloaded {len(reloaded)} modules: {', '.join(reloaded)}"))
            except Exception as exc:
                print(palette.error(f"Reload failed: {exc}"))
            continue
        if line.startswith("/model"):
            parts = line.split()
            if len(parts) < 2 or parts[1] not in ("gemini", "anthropic", "mock"):
                print(palette.error("Usage: /model <gemini|anthropic|mock> [model_name]"))
                continue
            backend = parts[1]
            model = parts[2] if len(parts) >= 3 else DEFAULT_MODELS[backend]
            try:
                loop.switch_adapter(reloader.make_adapter(backend, model))
                print(palette.ok(f"Switched adapter to {backend}:{model}"))
            except Exception as exc:
                print(palette.error(f"Switch failed: {exc}"))
            continue
        if line.startswith("/fork"):
            parts = line.split(maxsplit=1)
            event_id = parts[1] if len(parts) == 2 else None
            try:
                dest = fork_transcript(store.path, up_to_event_id=event_id)
                print(palette.ok(f"Forked transcript -> {dest}"))
            except Exception as exc:
                print(palette.error(f"Fork failed: {exc}"))
            continue

        try:
            reply = loop.step(line)
            print("\n" + palette.reply(reply))
        except Exception as exc:
            print("\n" + palette.error(f"Error: {exc}"))


def main() -> None:
    parser = argparse.ArgumentParser(description="humani_harness — model-agnostic coding harness")
    parser.add_argument("--repo", type=Path, default=Path("."), help="Workspace root")
    session_group = parser.add_mutually_exclusive_group()
    session_group.add_argument("--session", type=Path, default=None, help="Session JSONL path (resumes if it exists)")
    session_group.add_argument(
        "--resume", action="store_true", help=f"Resume the most recently modified session in {SESSIONS_DIR}/"
    )
    parser.add_argument(
        "--backend",
        choices=("gemini", "anthropic", "mock", "claude-cli"),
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
    args = parser.parse_args()

    color_force: bool | None = True if args.color else (False if args.no_color else None)
    palette = Palette.make(supports_color(sys.stdout, force=color_force))

    repo = args.repo.resolve()
    model = args.model or DEFAULT_MODELS[args.backend]
    session_path = args.session
    if args.resume:
        session_path = _latest_session_path()
        if session_path is None:
            print(f"No sessions found in {SESSIONS_DIR}/ to resume.", file=sys.stderr)
            sys.exit(2)
    session_path = session_path or _default_session_path(args.backend)

    if args.interactive or args.prompt is None:
        if args.backend == "claude-cli":
            print("claude-cli is a single-shot oracle; pass a prompt or use --backend anthropic.", file=sys.stderr)
            sys.exit(2)
        _run_repl(repo, session_path, args.backend, model, auto_approve=args.yes, palette=palette)
        return

    store = TranscriptStore(session_path)

    if args.backend == "claude-cli":
        oracle = ClaudeCLIOracle()
        res = oracle.run(args.prompt, repo, constraints_file=args.constraints)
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
        return

    loop = HarnessLoop(
        repo_root=repo,
        adapter=reloader.make_adapter(args.backend, model),
        transcript=store,
        rules_loader=RulesLoader(repo),
        runner=CommandRunner(repo),
    )
    print(loop.step(args.prompt))


if __name__ == "__main__":
    main()
