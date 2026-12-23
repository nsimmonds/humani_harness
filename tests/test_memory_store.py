from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from harness.memory_store import MemoryStore, _normalize_hints


class _TempStore:
    """Context manager yielding a MemoryStore backed by a temp file."""

    def __init__(self) -> None:
        self._tmp: tempfile.TemporaryDirectory | None = None
        self.store: MemoryStore | None = None

    def __enter__(self) -> MemoryStore:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self._tmp.name) / "m.db")
        return self.store

    def __exit__(self, *_) -> None:
        if self.store is not None:
            self.store.close()
        if self._tmp is not None:
            self._tmp.cleanup()


class HintNormalizationTest(unittest.TestCase):
    def test_strips_lowercases_dedupes_drops_empty_and_non_strings(self) -> None:
        got = _normalize_hints(["Python", "  python ", "", "   ", "Style", "style", 42])  # type: ignore[list-item]
        self.assertEqual(got, ["python", "style"])

    def test_order_preserved_for_first_occurrences(self) -> None:
        # Order matters: callers see hints in the order they supplied them,
        # not sorted. Sorting happens at `all_hints()` display time.
        self.assertEqual(
            _normalize_hints(["c", "a", "B", "a"]),
            ["c", "a", "b"],
        )


class RememberAndGetTest(unittest.TestCase):
    def test_body_is_stripped_and_hints_normalized(self) -> None:
        with _TempStore() as s:
            m = s.remember("  prefers four-space indent  ", ["Python", "python", "Style"])
            self.assertEqual(m.body, "prefers four-space indent")
            self.assertEqual(m.hints, ("python", "style"))
            self.assertEqual(m.use_count, 0)
            self.assertIsNone(m.last_used_at)

    def test_empty_body_rejected(self) -> None:
        with _TempStore() as s:
            with self.assertRaises(ValueError):
                s.remember("   ", ["python"])

    def test_provenance_fields_round_trip(self) -> None:
        with _TempStore() as s:
            m = s.remember(
                "x",
                [],
                source_event_id="evt_abc",
                source_provider="openai",
                source_model="gpt-5",
            )
            got = s.get(m.id)
            assert got is not None
            self.assertEqual(got.source_event_id, "evt_abc")
            self.assertEqual(got.source_provider, "openai")
            self.assertEqual(got.source_model, "gpt-5")


class SoftDeleteGateTest(unittest.TestCase):
    """The single most important invariant: no read path returns a deleted
    memory unless the caller explicitly asks via list_including_deleted."""

    def test_deleted_memory_disappears_from_every_read_path(self) -> None:
        with _TempStore() as s:
            m = s.remember("secret", ["topic"])
            self.assertTrue(s.delete(m.id))

            self.assertIsNone(s.get(m.id))
            self.assertEqual(s.all(), [])
            self.assertEqual(s.recall(["topic"]), [])
            self.assertEqual(s.all_hints(), [])
            # ...but the tombstone is still on disk for admin tools.
            self.assertEqual(len(s.list_including_deleted()), 1)

    def test_delete_is_idempotent(self) -> None:
        with _TempStore() as s:
            m = s.remember("x", [])
            self.assertTrue(s.delete(m.id))
            # Second delete finds no live row to mark; returns False rather
            # than silently overwriting the original deleted_at timestamp.
            self.assertFalse(s.delete(m.id))

    def test_undelete_restores_visibility(self) -> None:
        with _TempStore() as s:
            m = s.remember("x", ["topic"])
            s.delete(m.id)
            self.assertTrue(s.undelete(m.id))
            self.assertIsNotNone(s.get(m.id))
            self.assertEqual([x.id for x in s.recall(["topic"])], [m.id])


class RecallTest(unittest.TestCase):
    def test_returns_memories_matching_any_hint(self) -> None:
        with _TempStore() as s:
            a = s.remember("A", ["python", "style"])
            b = s.remember("B", ["review"])
            s.remember("C", ["unrelated"])
            got = {m.id for m in s.recall(["style", "review"])}
            self.assertEqual(got, {a.id, b.id})

    def test_unknown_hints_return_empty_without_error(self) -> None:
        with _TempStore() as s:
            s.remember("A", ["python"])
            self.assertEqual(s.recall(["never-used"]), [])

    def test_empty_hints_returns_empty(self) -> None:
        # Guard against a model emitting recall(hints=[]) and getting back
        # every memory it owns, which would defeat the point of recall.
        with _TempStore() as s:
            s.remember("A", ["python"])
            self.assertEqual(s.recall([]), [])

    def test_recall_bumps_last_used_and_use_count_for_matched_memories_only(self) -> None:
        with _TempStore() as s:
            a = s.remember("A", ["python"])
            b = s.remember("B", ["other"])
            s.recall(["python"], now=1000.0)
            s.recall(["python"], now=2000.0)

            got_a = s.get(a.id)
            got_b = s.get(b.id)
            assert got_a is not None and got_b is not None
            self.assertEqual(got_a.use_count, 2)
            self.assertEqual(got_a.last_used_at, 2000.0)
            # Memory B wasn't in the recall set; usage must not change.
            self.assertEqual(got_b.use_count, 0)
            self.assertIsNone(got_b.last_used_at)

    def test_bump_usage_false_leaves_counters_unchanged(self) -> None:
        with _TempStore() as s:
            a = s.remember("A", ["python"])
            s.recall(["python"], bump_usage=False)
            got = s.get(a.id)
            assert got is not None
            self.assertEqual(got.use_count, 0)


class AllHintsTest(unittest.TestCase):
    def test_distinct_alphabetized_live_hints_only(self) -> None:
        with _TempStore() as s:
            s.remember("A", ["python", "style"])
            s.remember("B", ["review", "python"])
            deleted = s.remember("C", ["ghost"])
            s.delete(deleted.id)
            # The menu that lands in the system prompt: no duplicates, no
            # hints belonging only to deleted memories, alphabetized so
            # the prompt diff is stable turn-to-turn.
            self.assertEqual(s.all_hints(), ["python", "review", "style"])


class EditTest(unittest.TestCase):
    def test_edit_replaces_entire_hint_set_atomically(self) -> None:
        # Semantics: `hints=` is a full replacement, not a merge. Users who
        # want to merge call .get() first and pass the union. Documented as
        # replacement because that matches how /memory edit will behave.
        with _TempStore() as s:
            m = s.remember("body", ["a", "b", "c"])
            updated = s.edit(m.id, hints=["b", "d"])
            assert updated is not None
            self.assertEqual(updated.hints, ("b", "d"))
            self.assertEqual(s.all_hints(), ["b", "d"])

    def test_edit_body_only_preserves_hints(self) -> None:
        with _TempStore() as s:
            m = s.remember("old", ["python"])
            updated = s.edit(m.id, body="new")
            assert updated is not None
            self.assertEqual(updated.body, "new")
            self.assertEqual(updated.hints, ("python",))

    def test_edit_of_deleted_memory_returns_none(self) -> None:
        with _TempStore() as s:
            m = s.remember("x", [])
            s.delete(m.id)
            self.assertIsNone(s.edit(m.id, body="new"))

    def test_edit_rejects_empty_body(self) -> None:
        with _TempStore() as s:
            m = s.remember("x", [])
            with self.assertRaises(ValueError):
                s.edit(m.id, body="   ")


class ReopenTest(unittest.TestCase):
    def test_store_can_reopen_existing_file(self) -> None:
        # Startup load path: the harness opens the store on every launch.
        # A fresh MemoryStore on an existing file must see prior data
        # without running migrations or losing rows.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.db"
            s1 = MemoryStore(path)
            m = s1.remember("persisted", ["persist"])
            s1.close()

            s2 = MemoryStore(path)
            try:
                got = s2.get(m.id)
                assert got is not None
                self.assertEqual(got.body, "persisted")
                self.assertEqual(got.hints, ("persist",))
            finally:
                s2.close()


class EnvOverrideTest(unittest.TestCase):
    def test_humani_memory_path_env_overrides_default(self) -> None:
        import os
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "custom.db"
            with mock.patch.dict(os.environ, {"HUMANI_MEMORY_PATH": str(target)}):
                s = MemoryStore()
                try:
                    self.assertEqual(s.path, target)
                    self.assertTrue(target.exists())
                finally:
                    s.close()


if __name__ == "__main__":
    unittest.main()
