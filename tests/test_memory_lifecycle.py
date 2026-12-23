"""Memory injection policy: bodies appear in context only on startup,
post-compaction, and recall. System prompt carries hints only."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from harness.adapters.base import TurnResult
from harness.adapters.mock_adapter import MockAdapter
from harness.core_loop import HarnessLoop
from harness.memory_store import MemoryStore
from harness.rules_loader import RulesLoader
from harness.sandbox import CommandRunner
from harness.transcript import TranscriptStore


def _loop(tmp: Path, turns, mem, *, adapter=None):
    store = TranscriptStore(tmp / "s.jsonl", session_id="mem")
    return HarnessLoop(
        repo_root=tmp,
        adapter=adapter or MockAdapter(turns),
        transcript=store,
        rules_loader=RulesLoader(tmp),
        runner=CommandRunner(tmp),
        memory_store=mem,
    ), store


class MemoryLifecycleTest(unittest.TestCase):
    def test_startup_resume_and_subsequent_steps(self) -> None:
        # Startup emits exactly one load; subsequent steps don't re-emit;
        # a relaunched session doesn't double-load.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem = MemoryStore(root / "mem.db")
            mem.remember("works in Pacific time", ["timezone"])

            loop1, store = _loop(root, [TurnResult(text="1"), TurnResult(text="2")], mem)
            loop1.step("a")
            loop1.step("b")
            loads = [e for e in store.events() if e.kind == "memory_load"]
            self.assertEqual(len(loads), 1)
            self.assertEqual(loads[0].payload["reason"], "startup")
            # Provenance stamp = active adapter at load time.
            self.assertEqual((loads[0].provider, loads[0].model), ("mock", "mock-1"))
            self.assertEqual(
                [m["body"] for m in loads[0].payload["memories"]],
                ["works in Pacific time"],
            )

            # Relaunch: new loop, same transcript -> prior load is detected,
            # no fresh startup load is written.
            store2 = TranscriptStore(root / "s.jsonl", session_id="mem")
            loop2 = HarnessLoop(
                repo_root=root, adapter=MockAdapter([TurnResult(text="x")]),
                transcript=store2, rules_loader=RulesLoader(root),
                runner=CommandRunner(root), memory_store=mem,
            )
            loop2.step("still here")
            self.assertEqual(
                len([e for e in store2.events() if e.kind == "memory_load"]), 1,
            )
            mem.close()

    def test_compaction_refreshes_memory_in_current_turn(self) -> None:
        # The critical guarantee: when compaction fires, the post-compaction
        # load must be in the message list the adapter sees ON THE SAME
        # TURN (not next turn), and the pre-compaction load must not survive
        # into the checkpoint.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem = MemoryStore(root / "mem.db")
            mem.remember("critical fact", ["topic"])

            captured: list[list[dict]] = []

            class Cap(MockAdapter):
                def complete(self, system_prompt, messages, tools, on_event=None):
                    captured.append([dict(m) for m in messages])
                    return super().complete(system_prompt, messages, tools, on_event)

            adapter = Cap([TurnResult(text="1"), TurnResult(text="2")])
            # Compact on the second turn only.
            adapter.should_compact = lambda m, t: len(captured) == 1  # type: ignore[method-assign]

            loop, store = _loop(root, [], mem, adapter=adapter)
            loop.step("a")
            loop.step("b")

            # Second turn's wire messages contain exactly one memory_load,
            # carrying the current body, labeled as a compaction load.
            second = captured[1]
            user_texts = [m["content"] for m in second if m.get("role") == "user"]
            load_lines = [t for t in user_texts if "memory load" in t.lower()]
            self.assertEqual(len(load_lines), 1)
            self.assertIn("compaction", load_lines[0].lower())
            self.assertIn("critical fact", load_lines[0])
            mem.close()

class RememberToolDispatchTest(unittest.TestCase):
    """Dispatch-side invariants for the `remember` tool: it writes a
    `memory_write` event, it ties the stored memory to the assistant turn
    that issued it via source_event_id, and it rejects non-list `hints`
    arguments (which some open-weight models emit as bare strings)."""

    def _one_turn_loop(self, tmp: Path, mem: MemoryStore, call):
        from harness.adapters.base import ToolCall
        turns = [TurnResult(tool_calls=[call]), TurnResult(text="done")]
        return _loop(tmp, turns, mem)

    def test_remember_writes_event_and_links_source_event_id(self) -> None:
        from harness.adapters.base import ToolCall
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem = MemoryStore(root / "mem.db")
            loop, store = self._one_turn_loop(
                root, mem,
                ToolCall("c1", "remember",
                         {"body": "pacific tz", "hints": ["timezone"]}),
            )
            loop.step("remember a fact")

            writes = [e for e in store.events() if e.kind == "memory_write"]
            self.assertEqual(len(writes), 1)
            # The write event names the memory and ties back to the assistant
            # turn that issued the tool call.
            assistant_turns = [
                e for e in store.events()
                if e.kind == "turn"
                and e.payload.get("message", {}).get("role") == "assistant"
            ]
            self.assertEqual(
                writes[0].payload["source_event_id"], assistant_turns[0].event_id,
            )
            # And the row in the store carries the same link.
            all_mems = mem.all()
            self.assertEqual(len(all_mems), 1)
            self.assertEqual(all_mems[0].source_event_id, assistant_turns[0].event_id)
            mem.close()

    def test_remember_rejects_non_list_hints(self) -> None:
        from harness.adapters.base import ToolCall
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem = MemoryStore(root / "mem.db")
            loop, store = self._one_turn_loop(
                root, mem,
                # A string, not a list -- would silently become six
                # single-character hints before the guard was added.
                ToolCall("c1", "remember", {"body": "fact", "hints": "python"}),
            )
            loop.step("misformatted remember")

            results = [e for e in store.events() if e.kind == "tool_result"]
            self.assertTrue(results[0].payload["is_error"])
            self.assertIn("list", results[0].payload["content"])
            # Nothing was persisted.
            self.assertEqual(mem.all(), [])
            self.assertFalse(
                any(e.kind == "memory_write" for e in store.events())
            )
            mem.close()


if __name__ == "__main__":
    unittest.main()
