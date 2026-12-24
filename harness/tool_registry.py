"""Share tool names and briefs between tool schemas and the prompt menu."""

from __future__ import annotations

from collections.abc import Iterable
from functools import wraps
from typing import Any, Callable, ParamSpec

P = ParamSpec("P")


# name -> brief. Last decoration wins, which matters under /reload: the
# reimported module's decorator runs again and overwrites the stale entry
# with the fresh brief.
_REGISTRY: dict[str, str] = {}


def model_tool(
    *, name: str, brief: str
) -> Callable[[Callable[P, dict[str, Any]]], Callable[P, dict[str, Any]]]:
    """Register a tool and supply its schema name and description."""

    def decorate(factory: Callable[P, dict[str, Any]]) -> Callable[P, dict[str, Any]]:
        _REGISTRY[name] = brief

        @wraps(factory)
        def spec(*args: P.args, **kwargs: P.kwargs) -> dict[str, Any]:
            return {**factory(*args, **kwargs), "name": name, "description": brief}

        return spec

    return decorate


def tool_menu(enabled_names: Iterable[str]) -> str:
    """Render brief descriptions for tools enabled on this request."""
    names = sorted(_REGISTRY.keys() & set(enabled_names))
    if not names:
        return ""
    lines = ["Available tools:"]
    lines.extend(f"- {name}: {_REGISTRY[name]}" for name in names)
    return "\n".join(lines)


def registered_tools() -> dict[str, str]:
    """Return a copy of the registry, for tests and debugging."""
    return dict(_REGISTRY)
