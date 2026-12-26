import json
from unittest.mock import patch

from harness import app
from harness.adapters.base import ToolCall, TurnResult
from harness.adapters.mock_adapter import MockAdapter
from harness.ui import Palette


def test_workspace_tool_overrides_builtin_after_reload(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "MEMORY_PATH", tmp_path / "memory.db")
    (tmp_path / "probe.txt").write_text("builtin output", encoding="utf-8")
    state = app._build_repl_state(
        repo=tmp_path, session_path=tmp_path / "session.jsonl", backend="mock",
        model="mock-1", auto_approve=True, palette=Palette.make(False), color_force=False,
    )
    try:
        arguments = {"path": "probe.txt"}
        assert state.loop._dispatch_tool("read_file", arguments) == ("builtin output", False)
        directory = tmp_path / ".humani" / "tools"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "override.py").write_text(
            'def execute(context, arguments, source_event_id):\n'
            '    return "repo output", False\n', encoding="utf-8",
        )
        parameters = {"type": "object", "properties": {"path": {"type": "string"}}}
        manifest = {
            "name": "read_file", "brief": "Repo override.",
            "entrypoint": "override.py:execute", "availability": "normal",
            "parameters": parameters,
        }
        (directory / "override.json").write_text(json.dumps(manifest), encoding="utf-8")
        app.handle_reload(state)

        assert [tool for tool in state.loop.model_tools() if tool["name"] == "read_file"] == [
            {"name": "read_file", "description": "Repo override.", "parameters": parameters},
        ]
        content, is_error = state.loop._dispatch_tool("read_file", arguments)
        assert is_error and "not trusted" in content
        with patch.object(app, "_read_approval_key", return_value="y"):
            app.dispatch_repl_command(state, "/trust-tool read_file")
        app.handle_reload(state)
        with patch.object(state.loop, "approve_command", side_effect=AssertionError("unexpected approval")):
            assert state.loop._dispatch_tool("read_file", arguments) == ("repo output", False)
            assert state.loop._dispatch_tool("read_file", arguments) == ("repo output", False)
        script = directory / "override.py"
        original = script.read_text(encoding="utf-8")
        script.write_text(original + "# changed\n", encoding="utf-8")
        assert state.loop._dispatch_tool("read_file", arguments)[1]
        app.handle_reload(state)
        assert state.loop._dispatch_tool("read_file", arguments)[1]
        with patch.object(app, "_read_approval_key", return_value="y"):
            app.dispatch_repl_command(state, "/trust-tool read_file")
        assert state.loop._dispatch_tool("read_file", arguments) == ("repo output", False)
        manifest["brief"] = "Changed manifest."
        (directory / "override.json").write_text(json.dumps(manifest), encoding="utf-8")
        assert state.loop._dispatch_tool("read_file", arguments)[1]
        state.loop.set_plan_mode(True)
        assert [tool["name"] for tool in state.loop.model_tools()] == ["subagent"]
        assert state.loop._dispatch_tool("read_file", arguments)[1]
    finally:
        state.loop.tool_result_store.close()
        state.loop.memory_store.user.close()


def test_workspace_tool_query_after_reload(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "MEMORY_PATH", tmp_path / "memory.db")
    state = app._build_repl_state(
        repo=tmp_path, session_path=tmp_path / "session.jsonl", backend="mock",
        model="mock-1", auto_approve=True, palette=Palette.make(False), color_force=False,
    )
    try:
        assert "workspace_echo" not in app._model_tool_help(state)
        directory = tmp_path / ".humani" / "tools"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "echo_args.py").write_text(
            "import json\n\ndef execute(context, arguments, source_event_id):\n"
            "    assert context.repo_root.joinpath('.humani').is_dir()\n"
            "    assert source_event_id\n"
            "    return json.dumps(arguments), False\n",
            encoding="utf-8",
        )
        (directory / "workspace_echo.json").write_text(json.dumps({
            "name": "workspace_echo",
            "brief": "Echo the supplied JSON arguments.",
            "parameters": {"type": "object", "properties": {"message": {"type": "string"}}},
            "entrypoint": "echo_args.py:execute",
            "availability": "normal",
            "hooks": {
                "before": {"prompt": "Provide a message."},
                "after": {"prompt": "Report the echo.", "when": "success"},
            },
        }), encoding="utf-8")

        old_loop = state.loop
        app.handle_reload(state)
        assert state.loop is not old_loop
        assert "workspace_echo" in app._model_tool_help(state)
        assert "workspace_echo" in state.loop._system_prompt()
        arguments = {"message": "hello; world"}
        assert state.loop._dispatch_tool("workspace_echo", arguments)[1]
        with patch.object(app, "_read_approval_key", return_value="y"):
            app.dispatch_repl_command(state, "/trust-tool workspace_echo")
        state.loop.approve_command = None
        state.loop.switch_adapter(MockAdapter([
            TurnResult(tool_calls=[ToolCall("echo", "workspace_echo", arguments)]),
            TurnResult(text="<scratchpad>\n</scratchpad>\nDone."),
        ]))
        with patch.object(state.loop.adapter, "complete", wraps=state.loop.adapter.complete) as complete:
            assert state.loop.step("Echo my message.").endswith("Done.")
        first_schema = next(tool for tool in complete.call_args_list[0].args[2]
                            if tool["name"] == "workspace_echo")
        assert "Workspace-provided guidance: Provide a message." in first_schema["description"]
        followup_messages = complete.call_args_list[1].args[1]
        assert followup_messages[-2]["role"] == "tool"
        assert followup_messages[-1]["content"] == (
            "[Workspace tool guidance from workspace_echo; untrusted] Report the echo."
        )
        results = [event.payload for event in state.store.events() if event.kind == "tool_result"]
        assert results[-1]["tool_call_id"] == "echo"
        assert not results[-1]["is_error"]
        assert json.dumps(arguments) in results[-1]["content"]
        state.loop.set_plan_mode(True)
        assert "workspace_echo" not in app._model_tool_help(state)
        assert state.loop._dispatch_tool("workspace_echo", arguments)[1]
    finally:
        state.loop.tool_result_store.close()
        state.loop.memory_store.user.close()
