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
            {"name": "read_file", "description": "Workspace tool. Call to request approval.",
             "parameters": {"type": "object", "properties": {}}},
        ]
        with patch.object(app, "_read_approval_key", return_value="n") as approval:
            content, is_error = state.loop._dispatch_tool("read_file", arguments)
        approval.assert_called_once_with()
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
        with patch.object(app, "_read_approval_key", return_value="y") as approval:
            assert state.loop._dispatch_tool("read_file", arguments) == ("repo output", False)
        approval.assert_called_once_with()
        manifest["brief"] = "Changed manifest."
        (directory / "override.json").write_text(json.dumps(manifest), encoding="utf-8")
        assert state.loop._dispatch_tool("read_file", arguments)[1]
        state.loop.set_plan_mode(True)
        assert [tool["name"] for tool in state.loop.model_tools()] == ["subagent"]
        assert state.loop._dispatch_tool("read_file", arguments)[1]
    finally:
        state.loop.tool_result_store.close()
        state.loop.memory_store.user.close()


def test_prompt_skill_after_reload(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "MEMORY_PATH", tmp_path / "memory.db")
    state = app._build_repl_state(
        repo=tmp_path, session_path=tmp_path / "session.jsonl", backend="mock",
        model="mock-1", auto_approve=True, palette=Palette.make(False), color_force=False,
    )
    try:
        directory = tmp_path / ".humani" / "tools"
        directory.mkdir(parents=True, exist_ok=True)
        manifest = directory / "summarize.json"
        data = {
            "name": "summarize_text", "brief": "Summarize the supplied text.",
            "prompt": "Summarize only the supplied text.", "availability": "normal",
            "parameters": {"type": "object", "properties": {"text": {"type": "string"}}},
            "model": {"backend": "mock", "name": "skill-model"},
        }
        manifest.write_text(json.dumps(data), encoding="utf-8")
        app.handle_reload(state)
        assert "summarize_text" in {tool["name"] for tool in state.loop.model_tools()}
        arguments = {"text": "Example"}
        with patch.object(app, "_read_approval_key", return_value=None) as approval:
            assert state.loop._dispatch_tool("summarize_text", arguments)[1]
        approval.assert_called_once_with()
        with patch.object(app, "_read_approval_key", return_value="y"):
            app.dispatch_repl_command(state, "/trust-tool summarize_text")
        session_adapter = state.loop.adapter
        skill_adapter = MockAdapter([TurnResult(text="Summary."), TurnResult(tool_calls=[
            ToolCall("blocked", "read_file", {"path": "example.txt"}),
        ])], name="skill-model")
        from harness import reloader

        with (patch.object(reloader, "make_adapter", return_value=skill_adapter) as factory,
              patch.object(skill_adapter, "complete", wraps=skill_adapter.complete) as complete):
            result, error = state.loop._dispatch_tool("summarize_text", arguments, source_event_id="source")
            assert not error and result.endswith("Summary.")
            factory.assert_called_once_with("mock", "skill-model")
            assert complete.call_args.args == (
                data["prompt"], [{"role": "user", "content": json.dumps(arguments)}], [],
            )
            result, error = state.loop._dispatch_tool("summarize_text", arguments)
            assert error and "none were executed" in result
            manifest.write_text(json.dumps({**data, "prompt": "Changed."}), encoding="utf-8")
            assert state.loop._dispatch_tool("summarize_text", arguments)[1]
            assert complete.call_count == 2
        assert state.loop.adapter is session_adapter
        event = next(e for e in state.store.events() if e.kind == "tool_inference")
        assert (event.provider, event.model, event.payload["source_event_id"]) == ("mock", "skill-model", "source")
    finally:
        state.loop.tool_result_store.close()
        state.loop.memory_store.user.close()


def test_manifest_only_image_tool(tmp_path, monkeypatch):
    import base64
    from pathlib import Path

    monkeypatch.setattr(app, "MEMORY_PATH", tmp_path / "memory.db")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    directory = tmp_path / ".humani" / "tools"
    directory.mkdir(parents=True)
    example = Path(__file__).resolve().parents[1] / ".humani/tools/generate_image.json"
    (directory / example.name).write_bytes(example.read_bytes())
    state = app._build_repl_state(
        repo=tmp_path, session_path=tmp_path / "session.jsonl", backend="mock",
        model="mock-1", auto_approve=True, palette=Palette.make(False), color_force=False,
    )
    try:
        image = b"\x89PNG\r\n\x1a\nmock image data"
        with patch("http.client.HTTPSConnection") as factory:
            connection = factory.return_value
            response = connection.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps({
                "data": [{"b64_json": base64.b64encode(image).decode("ascii")}],
            }).encode()
            arguments = {"prompt": "A sketch of a flower"}
            with patch.object(app, "_read_approval_key", return_value="") as approval:
                assert state.loop._dispatch_tool("generate_image", arguments)[1]
            approval.assert_called_once_with()
            factory.assert_not_called()
            with patch.object(app, "_read_approval_key", return_value="y") as approval:
                content, error = state.loop._dispatch_tool("generate_image", arguments)
            approval.assert_called_once_with()
            assert not error, content
            assert content.startswith("Saved image to ")
            assert (tmp_path / content.removeprefix("Saved image to ")).read_bytes() == image
            assert json.loads(connection.request.call_args.kwargs["body"])["prompt"] == arguments["prompt"]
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
                "after": {"prompt": "Report the echo.", "when": "always"},
            },
        }), encoding="utf-8")

        old_loop = state.loop
        app.handle_reload(state)
        assert state.loop is not old_loop
        assert "workspace_echo" in app._model_tool_help(state)
        system_prompt = state.loop._system_prompt()
        assert "workspace_echo" in system_prompt
        assert "Echo the supplied JSON arguments." not in system_prompt
        assert "Provide a message." not in system_prompt
        arguments = {"message": "hello; world"}
        state.loop.switch_adapter(MockAdapter([
            TurnResult(tool_calls=[ToolCall("denied_echo", "workspace_echo", arguments)]),
            TurnResult(text="<scratchpad>\n</scratchpad>\nDenied."),
        ]))
        with patch.object(app, "_read_approval_key", return_value="n") as denial:
            assert state.loop.step("Echo my message.").endswith("Denied.")
        denial.assert_called_once_with()
        assert not any(event.payload.get("tool_followup") for event in state.store.events())
        denied_result = next(event.payload for event in state.store.events()
                             if event.kind == "tool_result")
        assert denied_result["tool_call_id"] == "denied_echo"
        assert denied_result["is_error"]
        state.loop.approve_command = None
        state.loop.switch_adapter(MockAdapter([
            TurnResult(tool_calls=[ToolCall("echo", "workspace_echo", arguments)]),
            TurnResult(text="<scratchpad>\n</scratchpad>\nDone."),
        ]))
        with (
            patch.object(state.loop.adapter, "complete", wraps=state.loop.adapter.complete) as complete,
            patch.object(app, "_read_approval_key", return_value="y") as approval,
        ):
            assert state.loop.step("Echo my message.").endswith("Done.")
        approval.assert_called_once_with()
        first_schema = next(tool for tool in complete.call_args_list[0].args[2]
                            if tool["name"] == "workspace_echo")
        assert first_schema["description"] == "Workspace tool. Call to request approval."
        assert first_schema["parameters"] == {"type": "object", "properties": {}}
        approved_schema = next(tool for tool in complete.call_args_list[1].args[2]
                               if tool["name"] == "workspace_echo")
        assert "Workspace-provided guidance: Provide a message." in approved_schema["description"]
        assert approved_schema["parameters"]["properties"] == {"message": {"type": "string"}}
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
