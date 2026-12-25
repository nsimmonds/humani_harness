"""Model tool schemas and the shared menu derived from their descriptions."""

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


@model_tool(name="run_command", brief="Model tool to run a shell command in the workspace.")
def _run_command_spec() -> dict[str, Any]:
    return {
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    }

@model_tool(name="run_tests", brief="Model tool to run the pytest suite and report pass/fail results.")
def _run_tests_spec() -> dict[str, Any]:
    return {
        "parameters": {
            "type": "object",
            "properties": {
                "targets": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Test files or node ids relative to the workspace root "
                        "(e.g. 'tests/test_x.py' or 'tests/test_x.py::TestCase::test_y'). "
                        "Omit to run the whole tests/ directory."
                    ),
                },
                "extra_args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Extra pytest flags passed through verbatim (e.g. '-k expr', '-x').",
                },
            },
        },
    }

@model_tool(name="read_file", brief="Model tool to read a file or line range.")
def _read_file_spec() -> dict[str, Any]:
    return {
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "UTF-8 file relative to the workspace root."},
                "start_line": {"type": "integer", "description": "First line to read, 1-indexed and inclusive."},
                "end_line": {"type": "integer", "description": "Last line to read, 1-indexed and inclusive."},
            },
            "required": ["path"],
        },
    }

@model_tool(name="recall_tool_result", brief="Model tool to retrieve a truncated tool result.")
def _recall_tool_result_spec() -> dict[str, Any]:
    return {
        "parameters": {
            "type": "object",
            "properties": {
                "tool_id": {"type": "string", "description": "ID of the original tool call."},
            },
            "required": ["tool_id"],
        },
    }

@model_tool(name="remember", brief="Model tool to save a fact across sessions with user approval.")
def _remember_spec(scopes: tuple[str, ...]) -> dict[str, Any]:
    properties: dict[str, Any] = {
        "body": {"type": "string", "description": "Full text of the fact to save."},
        "hints": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Short lowercase recall labels. Omit for always-on facts.",
        },
    }
    if len(scopes) > 1:
        properties["scope"] = {
            "type": "string",
            "enum": list(scopes),
            "description": "Defaults to repo. Use user for facts that cross projects.",
        }
    return {
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": ["body"],
        },
    }

@model_tool(name="recall", brief="Model tool to find saved facts by hint.")
def _recall_spec() -> dict[str, Any]:
    return {
        "parameters": {
            "type": "object",
            "properties": {"hints": {"type": "array", "items": {"type": "string"}}},
            "required": ["hints"],
        },
    }

@model_tool(name="git", brief="Model tool to inspect changes, stage paths, commit, or push.")
def _git_spec() -> dict[str, Any]:
    return {
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "enum": ["status", "diff", "add", "commit", "push"]},
                "args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        'Optional arguments. Commit: ["-m", "message"]. Push: none. '
                        'Status: --short, --branch, --porcelain. '
                        'Diff: --staged, --cached, --stat, --name-only, --name-status, --check. '
                        'Add: explicit workspace-relative paths, no flags or globs.'
                    ),
                },
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    }

@model_tool(name="ls", brief="Model tool to list entries in a workspace directory.")
def _ls_spec() -> dict[str, Any]:
    return {
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Workspace-relative directory; defaults to the root."},
            },
            "additionalProperties": False,
        },
    }

@model_tool(name="find", brief="Model tool to find workspace paths by name pattern.")
def _find_spec() -> dict[str, Any]:
    return {
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Workspace-relative starting directory; defaults to the root."},
                "pattern": {"type": "string", "description": "Case-sensitive filename glob, such as *.py; defaults to *."},
            },
            "additionalProperties": False,
        },
    }

@model_tool(name="grep", brief="Model tool to search workspace text for a literal string.")
def _grep_spec() -> dict[str, Any]:
    return {
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Case-sensitive text to match; not a regex."},
                "path": {"type": "string", "description": "Workspace-relative file or directory; defaults to the root."},
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
    }

@model_tool(name="repo_grep", brief="Model tool to search workspace text for a literal string; store matches and return a search ID and file counts. Narrow the search if complete is false.")
def _repo_grep_spec() -> dict[str, Any]:
    return {
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Case-sensitive single-line literal string; not a regex."},
                "path": {"type": "string", "description": "Workspace-relative file or directory; defaults to the root."},
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
    }

@model_tool(name="grep_results", brief="Model tool to retrieve a bounded page from repo_grep by search ID; use match line numbers for targeted read_file calls.")
def _grep_results_spec() -> dict[str, Any]:
    return {
        "parameters": {
            "type": "object",
            "properties": {
                "search_id": {"type": "string", "description": "ID returned by repo_grep."},
                "path": {"type": "string", "description": "Optional exact workspace-relative file from the search."},
                "offset": {"type": "integer", "minimum": 0, "description": "Use next_offset from the previous page; defaults to 0."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "description": "Maximum rows; defaults to 20. A page may contain fewer to stay within the context budget."},
            },
            "required": ["search_id"],
            "additionalProperties": False,
        },
    }


EDIT_TOOL_NAME = "edit_file"


@model_tool(
    name=EDIT_TOOL_NAME,
    brief="Model tool to create a workspace file or replace text in one.",
)
def edit_tool_spec() -> dict[str, Any]:
    return {
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "UTF-8 file relative to the workspace root."},
                "old_string": {
                    "type": "string",
                    "description": "Unique exact text to replace. Use an empty string to create a new file (parent directory must exist).",
                },
                "new_string": {"type": "string"},
            },
            "required": ["path", "old_string", "new_string"],
        },
    }

PLAN_TOOL_NAME = "subagent"


@model_tool(name=PLAN_TOOL_NAME, brief="Model tool to ask a read-only subagent to investigate the workspace.")
def plan_tool_spec() -> dict[str, Any]:
    return {
        "parameters": {
            "type": "object",
            "properties": {"prompt": {"type": "string"}},
            "required": ["prompt"],
            "additionalProperties": False,
        },
    }


def build_model_tools(
    *, recall_results: bool, memory_scopes: tuple[str, ...] | None,
) -> list[dict[str, Any]]:
    tools = [
        _run_command_spec(), _run_tests_spec(), _read_file_spec(), _git_spec(),
        _ls_spec(), _find_spec(), _grep_spec(),
        _repo_grep_spec(), _grep_results_spec(),
    ]
    if recall_results:
        tools.append(_recall_tool_result_spec())
    if memory_scopes is not None:
        tools.extend([_remember_spec(memory_scopes), _recall_spec()])
    tools.append(edit_tool_spec())
    return tools
