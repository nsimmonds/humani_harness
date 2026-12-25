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


_PIP_PACKAGE = {
    "gemini": "google-genai",
    "anthropic": "anthropic",
    "openai": "openai",
    "vercel": "openai",
    "deepseek": "openai",
}


def make_adapter(backend: str, model: str) -> Any:
    """Build an adapter from the *current* module objects, so a prior reload is honored.

    Hosted-backend adapters lazy-import their SDK on construction. If the SDK
    isn't installed we convert the raw ImportError (whose "No module named 'X'"
    text is accurate but gives no fix) into a RuntimeError that names the
    pip package to install. Ollama and mock have no external dep.
    """
    try:
        if backend == "gemini":
            from harness.adapters.gemini_adapter import GeminiAdapter

            return GeminiAdapter(model=model)
        if backend == "anthropic":
            from harness.adapters.anthropic_adapter import AnthropicAdapter

            return AnthropicAdapter(model=model)
        if backend == "ollama":
            from harness.adapters.ollama_adapter import OllamaAdapter

            return OllamaAdapter(model=model)
        if backend == "openai":
            from harness.adapters.openai_adapter import OpenAIAdapter

            return OpenAIAdapter(model=model)
        if backend == "vercel":
            from harness.adapters.vercel_adapter import VercelAdapter

            return VercelAdapter(model=model)
        if backend == "deepseek":
            from harness.adapters.deepseek_adapter import DeepSeekAdapter

            return DeepSeekAdapter(model=model)
        from harness.adapters.mock_adapter import MockAdapter

        return MockAdapter([], name=model)
    except ImportError as exc:
        pkg = _PIP_PACKAGE.get(backend)
        if pkg:
            raise RuntimeError(
                f"{backend} backend needs the `{pkg}` package: pip install {pkg}"
            ) from exc
        raise


def rebuild_loop(
    repo_root: Path,
    transcript_path: Path,
    session_id: str,
    backend: str,
    model: str,
    *,
    approve_command: Any = None,
    approve_memory_write: Any = None,
    memory_store: Any = None,
    tool_result_store: Any = None,
    require_scratchpad: bool = False,
    reload: bool = True,
) -> Any:
    """Re-instantiate HarnessLoop from current modules, preserving session & history.

    Pass reload=False if the caller already ran reload_harness().
    `memory_store` is threaded through verbatim: callers that want memory
    tools available after /reload must pass the live store (sqlite handles
    don't survive module reload without being reopened, and we'd rather
    the caller own that decision than silently open a second file).
    """
    if reload:
        reload_harness("harness")

    from harness.core_loop import HarnessLoop
    from harness.rules_loader import RulesLoader
    from harness.sandbox import CommandRunner
    from harness.transcript import TranscriptStore

    store = TranscriptStore(transcript_path, session_id=session_id)
    return HarnessLoop(
        repo_root=repo_root,
        adapter=make_adapter(backend, model),
        transcript=store,
        rules_loader=RulesLoader(repo_root),
        runner=CommandRunner(repo_root),
        approve_command=approve_command,
        approve_memory_write=approve_memory_write,
        memory_store=memory_store,
        tool_result_store=tool_result_store,
        require_scratchpad=require_scratchpad,
    )
