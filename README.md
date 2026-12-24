# humani_harness

A domain-neutral, model-agnostic coding agent harness in Python with the Anthropic API as the default backend (Gemini also supported), interactive REPL mode, live self-reload (`/reload`), on-the-fly adapter switching (`/model`), and auditable JSONL transcripts. No opaque reasoning blobs.

## Quick start

Use a virtualenv. The install path below registers a `humani` console
script via `pyproject.toml`'s `[project.scripts]`; that script is a shim
pointing at whichever Python installed it. If you install into the system
Python, the shim lives in a system `bin/` and breaks the moment macOS
updates Python or Homebrew moves it. A per-repo venv keeps the shim
stable and keeps optional SDKs out of your global site-packages.

```bash
# One-time setup
python3 -m venv .venv
source .venv/bin/activate
pip install -e .                    # installs the `humani` console script

# Run tests (zero API spend)
python -m unittest discover -s tests -v

# Install the Anthropic SDK for the default backend
pip install anthropic
export ANTHROPIC_API_KEY="your-key-here"

# Optional: Gemini backend (--backend gemini or /model gemini)
pip install google-genai
export GEMINI_API_KEY="your-key-here"

# Optional: OpenAI backend (--backend openai or /model openai)
pip install openai
export OPENAI_API_KEY="your-key-here"

# Optional: Ollama backend for local open-weight models
# (--backend ollama or /model ollama). No pip install, no API key -- the
# adapter uses stdlib urllib against a local Ollama server. Pull a model
# first: `ollama pull qwen3:8b` (or llama3.1:8b, mistral:7b, deepseek-coder,
# ...). Override the server with OLLAMA_HOST=host:port. For a protected
# deployment (Ollama behind a reverse proxy that enforces auth), set
# OLLAMA_TOKEN to have the adapter send `Authorization: Bearer <token>`.

# Start interactive mode (defaults to anthropic:claude-opus-4-7)
humani
```

### Running `humani` outside the venv

Activating the venv every time is fine, but if you want `humani` to work
from any directory without `source .venv/bin/activate`, symlink the
console script into a directory already on your `PATH`:

```bash
ln -s "$PWD/.venv/bin/humani" ~/.local/bin/humani     # or /usr/local/bin
```

The symlink points into the venv, so the shim keeps using the venv's
Python and site-packages. If you ever delete or rebuild `.venv`, re-run
`pip install -e .` inside it; the symlink itself stays valid as long as
`.venv/bin/humani` exists.

`humani` reads `--repo` as the workspace root (default: current
directory), so run it from the project you want to work on, not from the
humani_harness checkout.

## Interactive REPL commands

- `!<command>` — run a shell command in the workspace root without going through the model. Output prints to the terminal with ANSI colors passed through (the model-facing copy has them stripped), is logged as a `shell` event, and is included in the model's context on your next prompt. The REPL also sets `FORCE_COLOR=1`, `CLICOLOR_FORCE=1`, and `PY_COLORS=1` for subprocesses so well-behaved CLIs still colorize when piped. Output is captured, so interactive programs (editors, pagers) won't work.

Pass `--color` / `--no-color` to force the harness UI colors on or off; without either, it enables them on a TTY and respects `NO_COLOR`.
- `/reload` — hot-reload `harness.*` modules from disk and rebuild the loop while keeping the same session transcript
- `/model <gemini|anthropic|mock> [model_name]` — swap adapters mid-session
- `/subagent <prompt>` — run an isolated child with a fresh adapter for the active session's backend and model. Prefix the prompt with `??` (for example, `/subagent ??Review this file`) to use the same downgrade settings as the main REPL: `HUMANI_DOWNGRADE_BACKEND` and `HUMANI_DOWNGRADE_MODEL`. If that backend is Ollama, it honors `OLLAMA_HOST`. The child can list directories and read text files within the workspace, but cannot run commands or edit files. It can propose edits in its reply for you to pass to the parent. The REPL prints the reply and child transcript path without adding either to the parent model's context. If the selected backend is hosted, workspace content the child reads may be sent to that provider.
- `/subagent-start <prompt>` — run the same read-only child in the background and return a job ID. The `??` prompt prefix works here too. Up to four jobs may be outstanding, including finished jobs you haven't collected.
- `/subagent-collect <job_id>` — print a finished job's reply and transcript path, or report that it's still running without waiting. Job IDs are local to the running REPL; quitting does not wait for unfinished jobs.
- `/fork [event_id]` — branch the current JSONL transcript
- `/session` — show active session ID, file path, and event count
- `/quit` (or `exit`) — exit

To pick up a previous session after restarting, use `--resume` (most recent file in `.harness_sessions/`) or `--session <path>`. The transcript is replayed as context and the session id is kept.

## One-shot CLI usage

```bash
# Default Anthropic API run (claude-opus-4-7)
humani --repo . "summarize this repo"

# Gemini API run
humani --backend gemini --repo . "summarize this repo"

# External oracle run using unmodified local claude CLI
humani --backend claude-cli --repo . --constraints evals/constraints_v1.md "your task"

# Anthropic API run with a specific model
humani --model claude-sonnet-4-5 --repo . "your task"
```

`cli.py` at the repo root is the historical entry-point shim and still
works (`python cli.py ...`); the installed `humani` command is the
preferred way now.

## Live progress feedback

While the model is working, the harness streams a terse summary to **stderr**:
narration text as it's generated, one `⏺ tool(args)` line per tool call the
instant the model commits to it, a per-turn end marker with token counts, and
(for Gemini) dimmed thinking traces. Partial JSON tool arguments are buffered
until they parse, so half-arguments never leak to the screen.

Nothing in this stream ever lands in the transcript or gets fed back to the
model on the next turn — it is display-only. The JSONL transcript remains the
single source of truth.

Opt out or override via env vars:

- `HUMANI_PROGRESS=none` — silence the progress stream entirely. (Also happens
  automatically when stderr is piped to a non-TTY.) `text` forces it on even
  in non-TTY contexts.
- `HUMANI_STREAM=0` — disable streaming in the Anthropic and Gemini adapters
  and fall back to the non-streaming request path. Useful for debugging or
  when an SDK version misbehaves.
- `HUMANI_GEMINI_THINKING=0` — disable Gemini's `include_thoughts` so no
  thinking parts are requested or displayed. Anthropic extended thinking is
  not enabled by this harness (doing so would require echoing the
  `thought_signature` back on the next turn, violating the no-opaque-reasoning
  principle); Claude's natural preamble text streams as the progress signal.
