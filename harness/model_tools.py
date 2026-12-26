"""Model tool schemas and the shared menu derived from their descriptions."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal

from . import builtin_tools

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
    after: dict[str, Any] | None = None
    workspace: bool = False
    trust_files: tuple[tuple[Path, str], ...] = ()
    model: dict[str, str] | None = None
    before: dict[str, Any] | None = None


EDIT_TOOL_NAME = "edit_file"


def manifest_bytes(path: Path) -> bytes:
    with path.open('rb') as stream:
        return stream.read(32_769)


def _validate_model(model: Any) -> None:
    if (not isinstance(model, dict) or model.keys() != {'backend', 'name'}
            or model['backend'] not in ('anthropic', 'openai', 'gemini', 'ollama', 'vercel', 'deepseek', 'mock')
            or not isinstance(model['name'], str) or not model['name'].strip()
            or not model['name'].isprintable() or len(model['name']) > 240):
        raise ValueError('model must specify a supported backend and a printable name')


def read_manifest(path: Path, *, raw: bytes | None = None) -> dict[str, Any]:
    raw = manifest_bytes(path) if raw is None else raw
    if len(raw) > 32_768:
        raise ValueError('manifest exceeds 32 KiB')
    data = json.loads(raw)
    required = {'name', 'brief', 'availability', 'parameters'}
    if not isinstance(data, dict) or not required <= data.keys() or data.keys() - required - {
        'hooks', 'model', 'entrypoint', 'prompt',
    }:
        raise ValueError('invalid tool manifest fields')
    if len(data.keys() & {'entrypoint', 'prompt'}) != 1:
        raise ValueError('expected exactly one of entrypoint or prompt')
    name, brief = data['name'], data['brief']
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_-]{0,63}', name):
        raise ValueError('invalid tool name')
    if not isinstance(brief, str) or not brief.strip() or not brief.isprintable() or len(brief) > 240:
        raise ValueError('brief must be a short printable line')
    if 'prompt' in data:
        prompt = data['prompt']
        if not isinstance(prompt, str) or not prompt.strip() or any(
            not char.isprintable() and char not in '\n\r\t' for char in prompt
        ):
            raise ValueError('prompt must be nonblank text')
    else:
        entrypoint = data['entrypoint']
        if not isinstance(entrypoint, str) or (
            entrypoint != 'action:generate_image'
            and not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*\.py:[A-Za-z_][A-Za-z0-9_]*', entrypoint)
        ):
            raise ValueError('entrypoint must be a sibling Python file and function or a supported action')
    if data['availability'] not in ('normal', 'plan', 'memory', 'results'):
        raise ValueError('invalid availability')
    parameters = data['parameters']
    if not isinstance(parameters, dict) or parameters.get('type') != 'object':
        raise ValueError('parameters must be an object schema')
    if 'model' in data:
        _validate_model(data['model'])
    if data.get('entrypoint') == 'action:generate_image' and data.get('model', {}).get('backend') != 'openai':
        raise ValueError('image generation requires an OpenAI model')
    hooks = data.get('hooks', {})
    if not isinstance(hooks, dict) or hooks.keys() - {'before', 'after'}:
        raise ValueError('expected before and/or after hooks')
    for phase, hook in hooks.items():
        keys = {'prompt', 'when'} if phase == 'after' else {'prompt'}
        if not isinstance(hook, dict) or not keys <= hook.keys() or hook.keys() - keys - {'model'}:
            raise ValueError(f'invalid {phase} hook')
        if 'model' in hook:
            _validate_model(hook['model'])
        prompt = hook['prompt']
        if not isinstance(prompt, str) or not prompt.strip() or not prompt.isprintable() or len(prompt) > 500:
            raise ValueError('hook prompt must be a short printable line')
        if phase == 'after' and hook['when'] not in ('always', 'success', 'failure'):
            raise ValueError('invalid after hook condition')
    json.dumps(parameters, allow_nan=False)
    return data


def register_manifest(data: dict[str, Any], handler: Handler, *, workspace: bool = False) -> ToolRegistration:
    name, brief = data['name'], data['brief']
    hooks = data.get('hooks', {})

    def schema(loop: HarnessLoop) -> dict[str, Any]:
        parameters = deepcopy(data['parameters'])
        if name == 'remember' and not workspace:
            scopes = loop._memory_write_scopes()
            if len(scopes) > 1:
                parameters['properties']['scope'] = {
                    'type': 'string', 'enum': list(scopes),
                    'description': 'Defaults to repo. Use user for facts that cross projects.',
                }
        before = hooks.get('before', {}).get('prompt')
        description = brief
        if before:
            description += (' Workspace-provided guidance: ' if workspace else ' ') + before
        return {'name': name, 'description': description, 'parameters': parameters}

    return ToolRegistration(
        brief, schema, handler, data['availability'], after=hooks.get('after'),
        workspace=workspace, model=data.get('model'), before=hooks.get('before'),
    )


def _load_builtins() -> dict[str, ToolRegistration]:
    tools = {}
    for path in sorted(Path(__file__).with_name('tool_manifests').glob('*.json')):
        data = read_manifest(path)
        module, function = data['entrypoint'].split(':')
        if module != 'builtin_tools.py' or data['name'] in tools:
            raise ValueError(f'Invalid bundled manifest: {path.name}')
        tools[data['name']] = register_manifest(data, getattr(builtin_tools, function))
    return tools


_REGISTRY = _load_builtins()


def tool_menu(enabled: Iterable[str | dict[str, Any]]) -> str:
    """Render advertised schemas, also accepting legacy built-in names."""
    briefs = {}
    for tool in enabled:
        if isinstance(tool, dict):
            briefs[tool["name"]] = tool["description"]
        elif tool in _REGISTRY:
            briefs[tool] = _REGISTRY[tool].brief
    if not briefs:
        return ""
    lines = ["Available tools:"]
    lines.extend(f"- {name}: {briefs[name]}" for name in sorted(briefs))
    return "\n".join(lines)


def discover_workspace_tools(root: Path) -> dict[str, ToolRegistration]:
    from .custom_tools import discover_tools

    return discover_tools(root)


def registered_tools() -> dict[str, str]:
    """Return tool briefs for compatibility and debugging."""
    return {name: tool.brief for name, tool in _REGISTRY.items()}


def enabled_tools(loop: HarnessLoop) -> dict[str, ToolRegistration]:
    """Select the same registrations for advertisement and dispatch."""
    allowed: set[Availability] = {"plan"} if loop.plan_mode else {"normal"}
    if not loop.plan_mode:
        if loop.memory_store is not None:
            allowed.add("memory")
        if loop.tool_result_store is not None:
            allowed.add("results")
    tools = {name: tool for name, tool in _REGISTRY.items() if tool.availability in allowed}
    if not loop.plan_mode:
        tools.update(getattr(loop, "workspace_tools", {}))
    return tools


def workspace_tool_is_trusted(loop: HarnessLoop, name: str, tool: ToolRegistration) -> bool:
    from .custom_tools import trust_matches

    return trust_matches(tool, loop.workspace_tool_trust.get(name))


def build_model_tools(loop: HarnessLoop) -> list[dict[str, Any]]:
    schemas = []
    for name, tool in enabled_tools(loop).items():
        if tool.workspace and not workspace_tool_is_trusted(loop, name, tool):
            schemas.append({
                'name': name,
                'description': 'Workspace tool. Call to request approval.',
                'parameters': {'type': 'object', 'properties': {}},
            })
        else:
            schemas.append(tool.schema(loop))
    return schemas
