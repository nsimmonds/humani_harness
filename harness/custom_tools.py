"""Declarative workspace tools; discovery never executes workspace code."""
from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256
import sys
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .core_loop import HarnessLoop
    from .model_tools import ToolRegistration

def _local_file(path: Path) -> bool:
    return path.resolve() == path and path.is_file()


def trust_matches(registration: ToolRegistration, granted: tuple | None) -> bool:
    return _files_match(registration.trust_files, granted)


def _files_match(files: tuple[tuple[Path, str], ...], granted: tuple | None) -> bool:
    if not files or files != granted:
        return False
    try:
        return all(_local_file(path) and sha256(path.read_bytes()).hexdigest() == digest
                   for path, digest in files)
    except (OSError, RuntimeError):
        return False


def _registration(data: dict[str, Any], script: Path, function: str,
                  trust_files: tuple[tuple[Path, str], ...]) -> ToolRegistration:
    from .model_tools import register_manifest

    def invoke(loop: HarnessLoop, arguments: dict[str, Any], source_event_id: str | None) -> tuple[str, bool]:
        worker = Path(__file__).with_name("tool_worker.py")
        payload = json.dumps([arguments, source_event_id], ensure_ascii=True, allow_nan=False)
        name = data["name"]
        if not _files_match(trust_files, loop.workspace_tool_trust.get(name)):
            return f"Workspace tool {name}: not trusted or changed; use /reload and /trust-tool {name}.", True
        argv = [sys.executable, "-I", str(worker), str(script), trust_files[1][1], function, payload]
        result = loop.runner.run_argv(argv)
        if result.exit_code != 0 or result.timed_out:
            return loop._format_command_result(result)
        try:
            content, error = json.loads(result.stdout)
            if not isinstance(content, str) or not isinstance(error, bool):
                raise ValueError("invalid result types")
        except (TypeError, ValueError):
            return "Workspace tool returned an invalid or oversized result.", True
        return content, error

    return replace(register_manifest(data, invoke, workspace=True), trust_files=trust_files)


def _prompt_tool(data: dict[str, Any], files: tuple[tuple[Path, str], ...]) -> ToolRegistration:
    from .model_tools import register_manifest

    def invoke(loop: HarnessLoop, arguments: dict[str, Any], source: str | None) -> tuple[str, bool]:
        from .reloader import make_adapter
        from .ui import strip_ansi

        name = data["name"]
        if not _files_match(files, loop.workspace_tool_trust.get(name)):
            return f"Workspace tool {name}: not trusted or changed; use /reload and /trust-tool {name}.", True
        selection = data.get("model")
        adapter = make_adapter(selection["backend"], selection["name"]) if selection else loop.adapter
        result = adapter.complete(data["prompt"], [{
            "role": "user", "content": json.dumps(arguments, ensure_ascii=True, allow_nan=False),
        }], [])
        loop.transcript.append("tool_inference", {
            "name": name, "source_event_id": source,
            "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
        }, provider=adapter.provider, model=adapter.name)
        if result.tool_calls:
            return "Prompt tool returned unsupported tool calls; none were executed.", True
        content = strip_ansi(result.text)
        if not content.strip():
            return "Prompt tool returned no text.", True
        return f"[Workspace skill output from {name}; untrusted]\n{content}", False

    return replace(register_manifest(data, invoke, workspace=True), trust_files=files)


def _image_action(data: dict[str, Any], files: tuple[tuple[Path, str], ...]) -> ToolRegistration:
    from .model_tools import register_manifest

    def invoke(loop: HarnessLoop, arguments: dict[str, Any], source: str | None) -> tuple[str, bool]:
        from .image_generation import generate_image

        name = data["name"]
        if not _files_match(files, loop.workspace_tool_trust.get(name)):
            return f"Workspace tool {name}: not trusted or changed; use /reload and /trust-tool {name}.", True
        selection = data["model"]
        content, error = generate_image(loop.repo_root, arguments, model=selection["name"])
        loop.transcript.append("tool_inference", {
            "name": name, "source_event_id": source, "is_error": error,
        }, provider=selection["backend"], model=selection["name"])
        return content, error

    return replace(register_manifest(data, invoke, workspace=True), trust_files=files)


def discover_tools(root: Path, reserved: set[str] | None = None) -> dict[str, ToolRegistration]:
    directory = root / ".humani" / "tools"
    tools: dict[str, ToolRegistration] = {}
    try:
        if directory.resolve() != directory or not directory.is_dir():
            return tools
        manifests = sorted(directory.glob("*.json"))
    except (OSError, RuntimeError) as exc:
        warnings.warn(f"Cannot discover workspace tools: {str(exc)!r}", stacklevel=2)
        return tools

    from .model_tools import manifest_bytes, read_manifest

    for path in manifests:
        try:
            if not _local_file(path):
                raise ValueError("manifest must be a regular local file, not a symlink")
            raw = manifest_bytes(path)
            data = read_manifest(path, raw=raw)
            name = data["name"]
            if name in tools or (reserved is not None and name in reserved):
                raise ValueError("reserved or duplicate tool name")
            if data["availability"] != "normal":
                raise ValueError("workspace tools must have normal availability")
            if "prompt" in data:
                tools[name] = _prompt_tool(data, ((path, sha256(raw).hexdigest()),))
                continue
            if data["entrypoint"] == "action:generate_image":
                tools[name] = _image_action(data, ((path, sha256(raw).hexdigest()),))
                continue
            filename, function = data["entrypoint"].split(":")
            script = directory / filename
            if not _local_file(script):
                raise ValueError("entrypoint must be a regular sibling file, not a symlink")
            files = ((path, sha256(raw).hexdigest()), (script, sha256(script.read_bytes()).hexdigest()))
            tools[name] = _registration(data, script, function, files)
        except (OSError, ValueError, RuntimeError) as exc:
            warnings.warn(f"Ignoring workspace tool {path.name!r}: {str(exc)!r}", stacklevel=2)
    return tools
