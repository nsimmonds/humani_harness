# "Humani"

"Humani", genitive of "humanus", meaning "of human". The Humani Harness is a human-in-the-loop coding harness designed for clarity into what your agents have done and are doing. It's intended for users who want to work in "pair programming" mode with agents rather than expect them to do all the work. Feel free to use it however you like, but both philosophically and practically the editorial we here believe that LLMs are tools, important ones, but ones that should be working alongside humans.

```Homo sum; humani nihil a me alienum puto```

> I am human; I consider nothing human alien to me.

  -- Terentius Publius Afer

<img src="Portrait_of_Terence_from_Vaticana%2C_Vat._lat.jpg" alt="Portrait of Terence" width="50%">

# Philosophy

Models are a commodity product, their outputs are largely fungible. Tooling that ties you to one model leaves you at the mercy of the provider, who can change behavior on a whim or alter your outputs, and who can unilaterally change the terms of your agreements on the fly.

Harnesses are software, they are a programming aid, they are not merely a portal for inference tokens. When a model is bad at something, the harness shouldn't throw more tokens until it gets it done, it should provide another way to do it. Inference is one element of a good coding harness, arguably the most important, but it's also a scarce resource and you should use it as little as possible.

# Humani Harness

A model-agnostic coding harness written in Python. Humani is a human-in-the-loop harness; it can call subagents but the intent is for the user to drive. Other harnesses will likely work better for "vibecoding" or massive untouched agent swarms. Humani is opinionated and it believes the best software is written in "centaur mode", which involves a human mind driving a powerful engine. I guess I mixed metaphors there, maybe it's more like Headmaster Transformer mode.

 With Humani, the human is in the driver's seat. The harness is your mighty steed, and the model is a thing the harness *uses*. You can swap on the fly, Humani shouldn't even notice that it is using something else, although model provenance is logged. Humani works best if you use "you" consistently to refer to the harness itself if you use natural language prompts.

## Featured Features

* Hot swapping models without interrupting the conversation
* A rich turn browser at `/browse` that will page you through the full context of each historic turn
* Native tooling that operates very quickly and doesn't pollute context
* Token optimmization via various levers
* No opaqueness, the model explains what it's doing out loud
* A robust, hierachical memory system, with per-repo memories and user memories stored in lightweight DBs rather than flat files
* Increased determinism by restricting model behavior and funneling actions through approved channels
* Offloading things that should be deterministic to tooling rather inference

## Getting started

Humani ships with adapters for several API hosts.

* Anthropic
* OpenAI
* Gemini
* Vercel
* DeepSeek
* Local Ollama

The existing pattern can be easily and quickly extended to other hosts.

Hosted backends need an API key and a vendor SDK; the local Ollama backend needs a running
`ollama` daemon and no keys at all. You can mix and match: install
several, pick one at launch with `--backend`, and switch mid-session
with `/model <backend> [model]`. You can call for upgrades or downgrades on
the fly, `!!` will tell the harness to call its high-end model, `??` will
downgrade to a smaller model.

Out of the box, the defaults are opus-4-7 for high (not the most recent,
but I personally find it to be a sweet spot) and local ollama for `??`.

### 1. Install the harness

Use a per-repo virtualenv. `pip install -e .` registers a `humani`
console script pointing at that venv's Python, which keeps optional
vendor SDKs out of your global site-packages and survives Homebrew /
macOS Python upgrades.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .                       # installs the `humani` console script
python -m unittest discover -s tests -v   # optional smoke test, zero API spend
```

If you want `humani` on your `PATH` without activating the venv every
time, symlink the shim:

```bash
ln -s "$PWD/.venv/bin/humani" ~/.local/bin/humani     # or /usr/local/bin
```

The symlink points into the venv, so the shim keeps using its Python
and site-packages. Rebuild `.venv`? Re-run `pip install -e .` inside
it; the symlink itself stays valid as long as `.venv/bin/humani`
exists. `humani` treats `--repo` as the workspace root (default: cwd),
so run it from the project you want to work on, not from this
checkout.

### 2. Pick a backend

| Backend     | Default model                 | SDK to install      | Env var                        |
| ----------- | ----------------------------- | ------------------- | ------------------------------ |
| `anthropic` | `claude-opus-4-7` (default)   | `pip install anthropic`    | `ANTHROPIC_API_KEY`            |
| `openai`    | `gpt-6.2-sol`                 | `pip install openai`       | `OPENAI_API_KEY`               |
| `gemini`    | `gemini-helium`               | `pip install google-genai` | `GEMINI_API_KEY`               |
| `vercel`    | `anthropic/claude-opus-4.7`   | `pip install openai`       | `VERCEL_AI_GATEWAY_API_KEY`    |
| `ollama`    | `qwen3:8b`                    | none (stdlib only)         | none (optional `OLLAMA_HOST`/`OLLAMA_TOKEN`) |
| `mock`      | `mock-1`                      | none                       | none (for tests)               |

Edit [`harness/models.toml`](harness/models.toml) to change the three model profiles:

- `default` selects the backend and model when you launch `humani` without `--backend`.
- `low_effort` selects the model for a single prompt prefixed with `??`.
- `high_effort` selects the model for a single prompt prefixed with `!!`.

The `[backends]` table sets the model for an explicitly selected backend when no model ID is supplied. `--model` and an explicit model ID in `/model` override those defaults. The `HUMANI_DOWNGRADE_*` and `HUMANI_PREMIUM_*` environment variables still override the corresponding effort profiles.

### 3. Hosted providers (API keys)

Install the SDK for the backend you want, export the key, and launch:

```bash
# Anthropic (the default; no --backend flag needed)
pip install anthropic
export ANTHROPIC_API_KEY="sk-ant-..."
humani

# OpenAI
pip install openai
export OPENAI_API_KEY="sk-..."
humani --backend openai

# Google Gemini
pip install google-genai
export GEMINI_API_KEY="..."
humani --backend gemini

# Vercel AI Gateway -- OpenAI-compatible, fans out to many vendors.
# Model IDs are "<vendor>/<model>", e.g. anthropic/claude-opus-4.7,
# openai/gpt-4o-mini, google/gemini-2.5-flash. Hit the /v1/models
# endpoint with your key to list the full catalog.
pip install openai
export VERCEL_AI_GATEWAY_API_KEY="..."
humani --backend vercel                            # uses default model
humani --backend vercel --model openai/gpt-4o-mini # override

# DeepSeek (direct API; uses the OpenAI SDK)
pip install openai
export DEEPSEEK_API_KEY="..."
humani --backend deepseek                           # deepseek-v4-flash
humani --backend deepseek --model deepseek-v4-pro
```

From an existing REPL with the key in its environment, use `/model deepseek`.
The direct connector supports text and tool calls with thinking mode disabled;
it does not accept image attachments.

### 4. Local open-weight models with Ollama

The Ollama backend uses stdlib `urllib` against a local server, so
there's no SDK to install and no API key. You do need `ollama`
installed and a model pulled.

```bash
# Install Ollama (macOS: brew install ollama; Linux: see ollama.com/download)
ollama serve &                 # start the daemon if it isn't already
ollama pull qwen3:8b           # or llama3.1:8b, mistral:7b, deepseek-coder, ...

humani --backend ollama                      # uses qwen3:8b
humani --backend ollama --model llama3.1:8b  # override
```

Point at a non-local server with `OLLAMA_HOST=host:port`. If Ollama
sits behind a reverse proxy that enforces auth, set `OLLAMA_TOKEN` and
the adapter will send `Authorization: Bearer <token>`.

### 5. Switching backends mid-session

Once the REPL is running, `/model` swaps adapters without losing
conversation state:

```
/model                              # show current backend:model
/model openai                       # switch to OpenAI, default model
/model vercel anthropic/claude-sonnet-5.6
/model ollama qwen3:8b
```

Failed switches (missing SDK, bad key, unreachable Ollama) leave the
previous adapter intact rather than wedging the session.

## Native workspace tools

Humani can and should list directories (`ls`), find paths by filename glob (`find`), and search file contents (`grep`) without using the shell. It is capable of calling bash commands, but they'll require approval in the session, while the native tools are by default permissionless. The `grep` tool requires [ripgrep](https://github.com/BurntSushi/ripgrep) (`rg`) on your `PATH`. It searches for a case-sensitive literal string and follows ripgrep’s default ignore rules when searching directories. The native `git` tool supports status, diff, staging explicit paths, committing staged changes, and pushing.

For large searches, `repo_grep(pattern, path)` uses the same literal ripgrep
search but persists matching lines in a session-scoped
SQLite database (`<session>.jsonl.grep.db`, beside the transcript). Its output
is a search ID, total match/file counts, and a bounded preview of the files.
`grep_results(search_id, path, offset, limit)` retrieves small pages of matches
with workspace-relative paths and line numbers; the optional path filters to
a single file. Follow `next_offset` until it is null, and use `read_file` for
surrounding lines. Long matching lines are stored in full but previewed in
the page around the first match. Neither tool needs shell approval.

Searches capture at most 8 MiB of raw ripgrep output and retain up to 10,000
matching lines or 2 MiB of logical row data, whichever comes first. Capped
searches report `complete: false` and a `cap_reason`; counts then describe
only the retained matches. Narrow the search to recover the rest. Each session
keeps its eight most recent search snapshots and reuses freed SQLite pages;
the database has a 64 MiB maximum page budget. If a path itself is too large
for a result page, its preview is flagged as `path_truncated` and the full
path remains in the database under the returned match ordinal.

Results are snapshots, so rerun
the search after relevant workspace edits. The database survives /reload and
/resume, but is not copied by /fork.

If the model ends a turn without a visible reply, Humani sends `status` once with tools disabled. If the retry is also silent, Humani displays a notice.

### Custom workspace tools

Built-in and workspace tools use the same manifest format and registry. Add a JSON manifest and a sibling Python file in `.humani/tools/`. For example, `workspace_echo.json`:

```json
{
  "name": "workspace_echo",
  "brief": "Echo the supplied message.",
  "entrypoint": "echo_args.py:execute",
  "availability": "normal",
  "parameters": {"type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]},
  "hooks": {
    "before": {"prompt": "Provide a message."},
    "after": {"prompt": "Report the echo.", "when": "success"}
  }
}
```

In `echo_args.py`:

```python
def execute(context, arguments, source_event_id):
    message = arguments.get("message")
    if not isinstance(message, str):
        return "message must be a string", True
    return message, False
```

The handler takes `(context, arguments, source_event_id)` and returns `(content, is_error)`. The workspace context exposes `repo_root`; it does not expose the live harness. The model sees the JSON Schema directly; the handler validates its arguments. Optional before hooks add guidance to the advertised tool description. After hooks add a follow-up after all results in the batch, on `always`, `success`, or `failure`. The bundled `edit_file` manifest uses `always` for its summary prompt.

Valid manifests appear at startup or after `/reload`. Invalid or old executable-style manifests are skipped with a warning. In normal mode, a valid workspace tool with the same name as a built-in replaces its schema, handler, and hooks. A blocked override does not fall back to the built-in. Workspace tools do not run in plan mode, and discovery never runs workspace code.

Before approval, the model sees only the workspace tool name, a generic approval notice, and an empty parameter schema. The manifest description, parameter definitions, and before-hook are shown only for the approved version. Denied or stale calls do not add after-hooks to the conversation.

The first call to a workspace tool prompts you to review and approve its manifest and, when present, its Python entrypoint. Press `y` to run the pending call and trust that exact version for the current session. You can also approve it in advance with `/trust-tool <name>`. Trust survives `/reload` but is not saved across restarts. If a file changes, calls are blocked until you reload and approve the new version. Workspace Python handlers run in a separate process with your user permissions, not in a security sandbox. The fingerprints do not cover code or data loaded at runtime.

## Interactive REPL commands

Paste multiline text directly into the interactive prompt. It stays in one editable draft until you press Enter. To insert a line break while typing, press Esc then Enter. Multiline drafts go to the model as a single prompt, even if a line starts with `!` or `/`. Piped input stays line-based, and `///` still inserts a line break in model prompts.

**Shift+Enter in iTerm2:** In Settings → Profiles → Keys → Key Mappings, add a mapping for Shift+Enter. Choose **Send Hex Code** and enter `0x1b 0x0d` (Esc, then Enter). Plain Enter still submits. This mapping applies to the whole iTerm2 profile.

- `!<command>` — run a shell command in the workspace root without going through the model. Output prints to the terminal with ANSI colors passed through (the model-facing copy has them stripped), is logged as a `shell` event, and is included in the model's context on your next prompt. The REPL also sets `FORCE_COLOR=1`, `CLICOLOR_FORCE=1`, and `PY_COLORS=1` for subprocesses so well-behaved CLIs still colorize when piped. Output is captured, so interactive programs (editors, pagers) won't work.

Pass `--color` / `--no-color` to force the harness UI colors on or off; without either, it enables them on a TTY and respects `NO_COLOR`.
- `/image` — attach the system clipboard image to the next model prompt. Works in any terminal on macOS, on Wayland with `wl-paste`, and on X11 with `xclip`. On other setups (including SSH without a forwarded clipboard), use `/image <path>` with a file on the machine running Humani. PNG, JPEG, and WebP files up to 10 MiB are accepted; the selected model must support vision. Each attachment replaces the previous one; use `/image --clear` to discard it before sending. Image bytes are sent to the selected model for that prompt and its tool-call follow-ups, but are not saved in history or replayed in later prompts.
- `/undo` — preview and confirm reversal of Humani’s latest file-edit turn in this session. It restores the original file contents and removes files created by that turn. It refuses if an affected file no longer matches the recorded edit or if the turn predates undo tracking. It does not rewind Git, shell commands, or other side effects.
- `/reload` — hot-reload `harness.*` modules from disk and rebuild the loop while keeping the same session transcript
- `/model <backend> [model_name]` — swap adapters mid-session
- `/plan <prompt>` — enter planning mode and send a prompt. The model can only call a read-only subagent; your direct REPL commands are unchanged. Follow-up prompts stay in plan mode across `/reload`, model switches, and session resume. Use `/plan` to check the mode or `/plan off` to exit without executing the plan.
- `/browse` — page through assistant turns. Each turn shows its scratchpad and reply by default, followed by any recorded tool results. Use `s` or `r` to toggle the scratchpad or reply and `c` to show the preceding user prompt.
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

## Image credit

[Portrait of Terence from the Vatican Library manuscript](https://commons.wikimedia.org/wiki/File:Portrait_of_Terence_from_Vaticana%2C_Vat._lat.jpg), via Wikimedia Commons.
