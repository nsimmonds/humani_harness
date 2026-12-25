import io
from contextlib import redirect_stdout

import pytest

from harness import app
from harness.scratchpad import LINE_FRAMING, ScratchpadParser, parse_scratchpad
from harness.transcript import TranscriptStore
from harness.ui import Palette


@pytest.mark.parametrize("text", [
    "\r\n<scratchpad>\r\n</scratchpad>\r\nreply\n<scratchpad>\nliteral",
    "plain\n<scratchpad>\nliteral",
    "<scratchpad>\ninline </scratchpad> mention\n</scratchpad>",
    "<scratchpad>\nunterminated\n</scratch",
    "<scratchpad>inline",
])
def test_chunk_boundaries_do_not_change_classification(text):
    def classify(chunks):
        parser = ScratchpadParser()
        segments = [segment for chunk in chunks for segment in parser.feed(chunk)] + parser.finish()
        assert "".join(raw for _, raw in segments) == text
        return [(kind, char) for kind, raw in segments for char in raw]

    expected = classify([text])
    assert classify(text) == expected
    for split in range(len(text) + 1):
        assert classify([text[:split], text[split:]]) == expected


def test_versioned_context_and_browser_preserve_literal_and_malformed_text(tmp_path):
    store = TranscriptStore(tmp_path / "s.jsonl")
    literal = "Escape the literal `<scratchpad>` tag.\nDo not hide the rest of the answer.\n"
    malformed = "<scratchpad>\nDo not hide this either.\n"
    later = "Reply.\n<scratchpad>\nliteral\n</scratchpad>\n"
    legacy = "before <scratchpad>legacy</scratchpad> after"
    for text, framing in [(legacy, None), (literal, LINE_FRAMING), (malformed, LINE_FRAMING),
                          ("<scratchpad>\nframe\n</scratchpad>\n" + later, LINE_FRAMING)]:
        payload = {"message": {"role": "assistant", "content": text}}
        if framing is not None:
            payload["scratchpad_framing"] = framing
        store.append("turn", payload)

    messages = store.active_messages()
    assert [msg["content"] for msg in messages] == [
        "before [scratchpad elided: 6 chars] after", literal, malformed,
        "[scratchpad elided: 6 chars]\n" + later,
    ]
    turns = app._collect_browse_turns(store)
    out = io.StringIO()
    with redirect_stdout(out):
        app._render_browse_frame(Palette.make(False), turns, 1, show_scratch=True,
                                 show_reply=True, show_context=False, message=None)
    assert "--- scratchpad(s) ---\n(none)" in out.getvalue()
    assert literal in out.getvalue()
    assert app._strip_scratchpads(malformed, LINE_FRAMING).endswith(malformed)
    assert parse_scratchpad(malformed).malformed

    store.append("compaction", {"messages": messages, "scratchpad_rendered": True})
    reopened = TranscriptStore(store.path, session_id=store.session_id)
    assert reopened.active_messages() == messages


def test_reload_preserves_framed_history_and_refreshes_progress(tmp_path, monkeypatch):
    from harness.progress import TextProgress

    monkeypatch.setattr(app, "MEMORY_PATH", tmp_path / "memory.db")
    monkeypatch.setenv("HUMANI_PROGRESS", "text")
    state = app._build_repl_state(
        repo=tmp_path, session_path=tmp_path / "s.jsonl", backend="mock",
        model="mock-1", auto_approve=True, palette=Palette.make(False), color_force=False,
    )
    try:
        old_progress = TextProgress(stream=io.StringIO(), color=False, reveal_scratch=True)
        state.progress = old_progress
        literal = "A literal `<scratchpad>` stays in context."
        state.store.append("turn", {
            "scratchpad_framing": LINE_FRAMING,
            "message": {"role": "assistant", "content": literal},
        })
        session_id = state.store.session_id
        app.handle_reload(state)
        assert state.store.session_id == session_id
        assert state.store is state.loop.transcript
        assert state.store.active_messages()[-1]["content"] == literal
        assert state.progress is state.loop.on_event
        assert state.progress is not old_progress
        assert state.progress.reveal_scratch

        (tmp_path / "example.txt").write_text("registry works", encoding="utf-8")
        assert "read_file" in {tool["name"] for tool in state.loop.model_tools()}
        assert state.loop._dispatch_tool("read_file", {"path": "example.txt"}) == ("registry works", False)
        state.loop.set_plan_mode(True)
        assert [tool["name"] for tool in state.loop.model_tools()] == ["subagent"]
        assert state.loop._dispatch_tool("read_file", {"path": "example.txt"})[1]
    finally:
        state.loop.tool_result_store.close()
        state.loop.memory_store.user.close()
