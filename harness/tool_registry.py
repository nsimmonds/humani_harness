"""Tool decoration + collation.

The `@model_tool(name=..., brief=...)` decorator marks any callable (or a
callable-returning factory like `edit_tool_spec`) as model-visible and records
a one-line `brief` for the system-prompt tool menu. The module keeps a
process-wide registry keyed by tool name, so `tool_menu()` can render it
independent of which adapter/instance built the spec.

The decorator is deliberately non-invasive: it attaches metadata and returns
the original callable unchanged. Nothing in the dispatch path depends on it;
the registry is purely an index for the collator. That keeps this step a
label-only change -- removing every decoration would leave behavior
identical minus the system-prompt menu.
"""

from __future__ import annotations

from typing import Callable, TypeVar

F = TypeVar("F", bound=Callable[..., object])


# name -> brief. Last decoration wins, which matters under /reload: the
# reimported module's decorator runs again and overwrites the stale entry
# with the fresh brief.
_REGISTRY: dict[str, str] = {}


def model_tool(*, name: str, brief: str) -> Callable[[F], F]:
    """Register `name` -> `brief` and tag the callable. Returns it unchanged."""

    def decorate(fn: F) -> F:
        _REGISTRY[name] = brief
        try:
            fn.__model_tool_name__ = name  # type: ignore[attr-defined]
            fn.__model_tool_brief__ = brief  # type: ignore[attr-defined]
        except (AttributeError, TypeError):
            pass
        return fn

    return decorate


def tool_menu() -> str:
    """Render the registered tools as a compact `- name -- brief` list.

    Returns an empty string when nothing is registered so callers can splice
    the result into a system prompt without conditional glue.
    """
    if not _REGISTRY:
        return ""
    lines = ["Tools available to you (call by name):"]
    for name in sorted(_REGISTRY):
        lines.append(f"- {name} -- {_REGISTRY[name]}")
    return "\n".join(lines)


def registered_tools() -> dict[str, str]:
    """Return a copy of the registry, for tests and debugging."""
    return dict(_REGISTRY)
