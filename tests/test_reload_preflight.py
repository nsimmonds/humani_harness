"""Exercise /reload in a child process, never in the running session."""

import subprocess
import sys
from pathlib import Path


_PROBE = r'''
import sys
from pathlib import Path

from harness import app
from harness.adapters.base import ToolCall, TurnResult
from harness.ui import Palette

root = Path(sys.argv[1]).resolve()
app.MEMORY_PATH = root / "memory.db"
state = app._build_repl_state(
    repo=root, session_path=root / "session.jsonl", backend="mock",
    model="mock-1", auto_approve=False, palette=Palette.make(False), color_force=False,
)
try:
    old_loop = state.loop
    session_id = state.store.session_id
    state.store.append("turn", {"message": {"role": "user", "content": "before reload"}})
    (root / "probe.txt").write_text("reload probe content", encoding="utf-8")

    app.dispatch_repl_command(state, "/reload")
    assert state.loop is not old_loop, "/reload did not replace the loop"
    assert state.store.session_id == session_id, "/reload changed the session ID"
    assert any(m.get("content") == "before reload" for m in state.store.active_messages())
    assert "read_file" in {tool["name"] for tool in state.loop.model_tools()}

    from harness.adapters.mock_adapter import MockAdapter

    state.loop.switch_adapter(MockAdapter([
        TurnResult(tool_calls=[ToolCall("probe", "read_file", {"path": "probe.txt"})]),
        TurnResult(text="<scratchpad>\n</scratchpad>\nReload probe complete."),
    ]))
    assert state.loop.step("Read probe.txt").endswith("Reload probe complete.")
    results = [e.payload for e in state.store.events() if e.kind == "tool_result"]
    assert len(results) == 1, results
    assert results[0]["tool_call_id"] == "probe", results
    assert not results[0]["is_error"], results
    assert results[0]["content"] == "reload probe content", results
finally:
    state.loop.tool_result_store.close()
    state.loop.memory_store.user.close()
'''


def test_reload_preflight(tmp_path):
    checkout = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", _PROBE, str(tmp_path)],
        cwd=checkout, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, (
        f"Isolated reload probe failed ({result.returncode}).\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
