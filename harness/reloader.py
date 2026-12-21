from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any


def reload_harness(package_prefix: str = "harness") -> list[str]:
    """Reload loaded modules under `package_prefix` deepest-first so self-edits take effect live."""
    importlib.invalidate_caches()
    targets = [
        name
        for name, mod in list(sys.modules.items())
        if mod is not None and (name == package_prefix or name.startswith(f"{package_prefix}."))
    ]
    # Reload deepest modules first (adapters, helpers), then core_loop, then top-level package
    targets.sort(key=lambda n: n.count("."), reverse=True)
    reloaded: list[str] = []
    for name in targets:
        mod = sys.modules.get(name)
        if mod is not None and getattr(mod, "__file__", None):
            importlib.reload(mod)
            reloaded.append(name)
    return reloaded


def rebuild_loop(
    repo_root: Path,
    transcript_path: Path,
    session_id: str,
    backend: str,
    model: str,
    *,
    approve_command: Any = None,
) -> Any:
    """Reload harness modules and re-instantiate HarnessLoop preserving session & history."""
    reload_harness("harness")

    from harness.adapters.anthropic_adapter import AnthropicAdapter
    from harness.adapters.gemini_adapter import GeminiAdapter
    from harness.adapters.mock_adapter import MockAdapter
    from harness.core_loop import HarnessLoop
    from harness.rules_loader import RulesLoader
    from harness.sandbox import CommandRunner
    from harness.transcript import TranscriptStore

    if backend == "gemini":
        adapter = GeminiAdapter(model=model)
    elif backend == "anthropic":
        adapter = AnthropicAdapter(model=model)
    else:
        adapter = MockAdapter([])

    store = TranscriptStore(transcript_path, session_id=session_id)
    return HarnessLoop(
        repo_root=repo_root,
        adapter=adapter,
        transcript=store,
        rules_loader=RulesLoader(repo_root),
        runner=CommandRunner(repo_root),
        approve_command=approve_command,
    )
