# humani_harness

A domain-neutral, model-agnostic coding agent harness in Python with Gemini API as the default backend, interactive REPL mode, live self-reload (`/reload`), on-the-fly adapter switching (`/model`), and auditable JSONL transcripts. No opaque reasoning blobs.

## Quick start

```bash
# Run tests (zero API spend)
python3 -m unittest discover -s tests -v

# Install Google Gen AI SDK for the default Gemini backend
pip install google-genai
export GEMINI_API_KEY="your-key-here"

# Start interactive mode (defaults to gemini:gemini-helium)
python3 cli.py
```

## Interactive REPL commands

- `/reload` — hot-reload `harness.*` modules from disk and rebuild the loop while keeping the same session transcript
- `/model <gemini|anthropic|mock> [model_name]` — swap adapters mid-session
- `/fork [event_id]` — branch the current JSONL transcript
- `/session` — show active session ID, file path, and event count
- `/quit` (or `exit`) — exit

To pick up a previous session after restarting, use `--resume` (most recent file in `.harness_sessions/`) or `--session <path>`. The transcript is replayed as context and the session id is kept.

## One-shot CLI usage

```bash
# Default Gemini API run (gemini-helium)
python3 cli.py --repo . "summarize this repo"

# External oracle run using unmodified local claude CLI
python3 cli.py --backend claude-cli --repo . --constraints evals/constraints_v1.md "your task"

# Direct Anthropic API run
python3 cli.py --backend anthropic --model claude-sonnet-4-5 --repo . "your task"
```
