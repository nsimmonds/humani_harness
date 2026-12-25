"""Model tool schemas and the shared menu derived from their descriptions."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Literal

if TYPE_CHECKING:
    from .core_loop import HarnessLoop


Handler = Callable[["HarnessLoop", dict[str, Any], str | None], tuple[str, bool]]
Availability = Literal["normal", "memory", "results", "plan"]


@dataclass(frozen=True)
class ToolRegistration:
    brief: str
    schema: Callable[[HarnessLoop], dict[str, Any]]
    handler: Handler
    availability: Availability


_REGISTRY: dict[str, ToolRegistration] = {}


def loop_method(name: str) -> Handler:
    """Resolve the method on the live loop, including after /reload."""
    def invoke(loop: HarnessLoop, arguments: dict[str, Any], _source: str | None) -> tuple[str, bool]:
        return getattr(loop, name)(arguments)

    return invoke


def model_tool(
    *, name: str, brief: str, handler: Handler, availability: Availability = "normal",
    schema_args: Callable[[HarnessLoop], tuple[Any, ...]] | None = None,
):
    """Register a schema, dispatch handler, and availability together."""
    def decorate(factory: Callable[..., dict[str, Any]]):
        def spec(*args: Any) -> dict[str, Any]:
            return {**factory(*args), "name": name, "description": brief}

        def schema_for_loop(loop: HarnessLoop) -> dict[str, Any]:
            return spec(*(schema_args(loop) if schema_args is not None else ()))

        _REGISTRY[name] = ToolRegistration(brief, schema_for_loop, handler, availability)
        return spec

    return decorate


def tool_menu(enabled_names: Iterable[str]) -> str:
    """Render brief descriptions for tools enabled on this request."""
    names = sorted(_REGISTRY.keys() & set(enabled_names))
    if not names:
        return ""
    lines = ["Available tools:"]
    lines.extend(f"- {name}: {_REGISTRY[name].brief}" for name in names)
    return "\n".join(lines)


def registered_tools() -> dict[str, str]:
    """Return tool briefs for compatibility and debugging."""
    return {name: tool.brief for name, tool in _REGISTRY.items()}


@model_tool(name="run_command", brief="Model tool to run a shell command in the workspace.", handler=loop_method("_run_command"))
def _run_command_spec() -> dict[str, Any]:
    return {
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    }

@model_tool(name="run_tests", brief="Model tool to run the pytest suite and report pass/fail results.", handler=loop_method("_dispatch_run_tests"))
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

@model_tool(name="read_file", brief="Model tool to read a file or line range.", handler=loop_method("_read_file"))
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

@model_tool(name="recall_tool_result", brief="Model tool to retrieve a truncated tool result.", handler=loop_method("_recall_tool_result"), availability="results")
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

@model_tool(
    name="remember",
    brief="Model tool to save a fact across sessions with user approval.",
    handler=lambda loop, args, source: loop._remember(args, source),
    availability="memory",
    schema_args=lambda loop: (loop._memory_write_scopes(),),
)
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

@model_tool(name="recall", brief="Model tool to find saved facts by hint.", handler=loop_method("_recall"), availability="memory")
def _recall_spec() -> dict[str, Any]:
    return {
        "parameters": {
            "type": "object",
            "properties": {"hints": {"type": "array", "items": {"type": "string"}}},
            "required": ["hints"],
        },
    }

@model_tool(name="git", brief="Model tool to inspect changes, stage paths, commit, or push.", handler=loop_method("_dispatch_git"))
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

@model_tool(name="ls", brief="Model tool to list entries in a workspace directory.", handler=lambda loop, args, _: loop._list_workspace("ls", args))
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

@model_tool(name="find", brief="Model tool to find workspace paths by name pattern.", handler=lambda loop, args, _: loop._list_workspace("find", args))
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

@model_tool(name="grep", brief="Model tool to search workspace text for a literal string.", handler=loop_method("_grep_workspace"))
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

@model_tool(name="repo_grep", brief="Model tool to search workspace text for a literal string; store matches and return a search ID and file counts. Narrow the search if complete is false.", handler=lambda loop, args, _: loop._repo_search("repo_grep", args))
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

@model_tool(name="grep_results", brief="Model tool to retrieve a bounded page from repo_grep by search ID; use match line numbers for targeted read_file calls.", handler=lambda loop, args, _: loop._repo_search("grep_results", args))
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
    handler=loop_method("_edit_file"),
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


@model_tool(name=PLAN_TOOL_NAME, brief="Model tool to ask a read-only subagent to investigate the workspace.", handler=loop_method("_plan_subagent"), availability="plan")
def plan_tool_spec() -> dict[str, Any]:
    return {
        "parameters": {
            "type": "object",
            "properties": {"prompt": {"type": "string"}},
            "required": ["prompt"],
            "additionalProperties": False,
        },
    }


def enabled_tools(loop: HarnessLoop) -> dict[str, ToolRegistration]:
    """Select the same registrations for advertisement and dispatch."""
    allowed: set[Availability] = {"plan"} if loop.plan_mode else {"normal"}
    if not loop.plan_mode:
        if loop.memory_store is not None:
            allowed.add("memory")
        if loop.tool_result_store is not None:
            allowed.add("results")
    return {name: tool for name, tool in _REGISTRY.items() if tool.availability in allowed}


def build_model_tools(loop: HarnessLoop) -> list[dict[str, Any]]:
    return [tool.schema(loop) for tool in enabled_tools(loop).values()]
