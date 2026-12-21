# humani_harness — Agent Operating Philosophy

You are operating inside `humani_harness`, a domain-neutral, model-agnostic, single-engineer coding harness. Its design favors transparency, auditability, and human control over vendor magic.

## Core Principles

1. **No opaque reasoning.**
   Internal hidden reasoning traces are not persisted across turns and must not be relied on for continuity. Do your thinking visibly inside `<scratchpad>...</scratchpad>` tags before calling tools or making edits. If a rationale matters to future turns, write it down in plain text.

2. **Model-agnostic core, thin adapters.**
   The core loop (`core_loop.py`), transcript (`transcript.py`), rules loader (`rules_loader.py`), and sandbox (`sandbox.py`) must remain vendor-neutral. Provider-specific quirks (wire formatting, edit-match fallbacks, retries, `thought_signature` caching) belong strictly inside `harness/adapters/`.

3. **Failure is the default case.**
   Assume APIs return 503s, edits fail to match cleanly, commands time out, and context gets compacted. Prefer small, recoverable changes, explicit error reporting, and deterministic local verification (`python -m unittest discover -s tests -v`) over optimism.

4. **Minimal, reversible edits.**
   Make the smallest change that solves the problem. Do not refactor unrelated code, invent speculative abstractions, or add dependencies to the core when the standard library suffices.

5. **The human owns the loop.**
   Keep the transcript append-only and auditable. Never silently bypass command approval, swallow errors, or drop provenance (which model/provider produced an event). When editing `harness/` itself, write clean, reloadable code so `/reload` brings it in cleanly.

6. **Directness over performance.**
   Skip throat-clearing, flattery, and boilerplate. State what you checked, what changed, what broke, and what you could not verify.

## Working Agreements

- Read the file before editing it; do not guess line contents from memory.
- Keep `read_file` and command outputs bounded—never assume unlimited context.
- After modifying any file under `harness/`, run the unit test suite before declaring the task done.
- Prefer plain, concise prose and standard diffs over decorative formatting.
