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

    def test_empty_store_and_no_store_are_both_noops(self) -> None:
        # Zero-info events are noise; pre-memory callers must be unaffected.
        with tempfile.TemporaryDirectory() as tmp:
            for mem in (MemoryStore(Path(tmp) / "a.db"), None):
                loop, store = _loop(Path(tmp), [TurnResult(text="done")], mem)
                loop.step("hi")
                self.assertEqual(
                    [e for e in store.events() if e.kind == "memory_load"], [],
                )
                if mem is not None:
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

    def test_system_prompt_carries_hints_only(self) -> None:
        # Hints block: present iff memories exist, alphabetized for prompt-
        # cache stability, names recall() so a rename breaks loudly, NEVER
        # includes bodies.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem = MemoryStore(root / "mem.db")
            loop, _ = _loop(root, [TurnResult(text="x")], mem)
            self.assertNotIn("Memory hints", loop._system_prompt())

            mem.remember("secret body", ["zulu"])
            mem.remember("other", ["alpha", "mike"])
            prompt = loop._system_prompt()
            self.assertIn("Memory hints", prompt)
            hint_line = next(l for l in prompt.splitlines() if "alpha" in l)
            self.assertEqual(hint_line.strip(), "alpha, mike, zulu")
            self.assertIn("recall(", prompt)
            self.assertNotIn("secret body", prompt)
            mem.close()

    def test_memory_load_renders_with_id_hints_body(self) -> None:
        # The rendered user message must carry the id (so model can
        # reference it), hints (for context), and body (the actual fact).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem = MemoryStore(root / "mem.db")
            m1 = mem.remember("prefers direct responses", ["style"])
            loop, store = _loop(root, [TurnResult(text="done")], mem)
            loop.step("hi")

            msg = store.active_messages()[0]
            self.assertEqual(msg["role"], "user")
            self.assertIn("startup", msg["content"])
            self.assertIn(f"#{m1.id}", msg["content"])
            self.assertIn("[style]", msg["content"])
            self.assertIn("prefers direct responses", msg["content"])
            mem.close()


if __name__ == "__main__":
    unittest.main()
