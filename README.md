# humani_harness

A domain-neutral, model-agnostic coding agent harness in Python with the Anthropic API as the default backend (Gemini also supported), interactive REPL mode, live self-reload (`/reload`), on-the-fly adapter switching (`/model`), and auditable JSONL transcripts. No opaque reasoning blobs.

## Quick start

```bash
# Run tests (zero API spend)
python3 -m unittest discover -s tests -v

# Install the Anthropic SDK for the default backend
pip install anthropic
export ANTHROPIC_API_KEY="your-key-here"

# Optional: Gemini backend (--backend gemini or /model gemini)
pip install google-genai
export GEMINI_API_KEY="your-key-here"

# Start interactive mode (defaults to anthropic:claude-opus-4-7)
python3 cli.py
```

## Interactive REPL commands

- `!<command>` — run a shell command in the workspace root without going through the model. Output prints to the terminal with ANSI colors passed through (the model-facing copy has them stripped), is logged as a `shell` event, and is included in the model's context on your next prompt. The REPL also sets `FORCE_COLOR=1`, `CLICOLOR_FORCE=1`, and `PY_COLORS=1` for subprocesses so well-behaved CLIs still colorize when piped. Output is captured, so interactive programs (editors, pagers) won't work.

Pass `--color` / `--no-color` to force the harness UI colors on or off; without either, it enables them on a TTY and respects `NO_COLOR`.
- `/reload` — hot-reload `harness.*` modules from disk and rebuild the loop while keeping the same session transcript
- `/model <gemini|anthropic|mock> [model_name]` — swap adapters mid-session
- `/fork [event_id]` — branch the current JSONL transcript
- `/session` — show active session ID, file path, and event count
- `/quit` (or `exit`) — exit

To pick up a previous session after restarting, use `--resume` (most recent file in `.harness_sessions/`) or `--session <path>`. The transcript is replayed as context and the session id is kept.

## One-shot CLI usage

```bash
# Default Anthropic API run (claude-opus-4-7)
python3 cli.py --repo . "summarize this repo"

# Gemini API run
python3 cli.py --backend gemini --repo . "summarize this repo"

# External oracle run using unmodified local claude CLI
python3 cli.py --backend claude-cli --repo . --constraints evals/constraints_v1.md "your task"

# Anthropic API run with a specific model
python3 cli.py --model claude-sonnet-4-5 --repo . "your task"
```
