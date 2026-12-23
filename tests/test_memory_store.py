from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from harness.memory_store import MemoryStore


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


class RememberTest(unittest.TestCase):
    def test_body_stripped_hints_normalized_and_provenance_round_trips(self) -> None:
        # One happy-path write exercises body stripping, hint normalization,
        # counter defaults, and the five provenance columns in one go.
        with _TempStore() as s:
            m = s.remember(
                "  prefers four-space indent  ",
                ["Python", "python", "Style"],
                source_event_id="evt_abc",
                source_provider="openai",
                source_model="gpt-5",
            )
            self.assertEqual(m.body, "prefers four-space indent")
            self.assertEqual(m.hints, ("python", "style"))
            self.assertEqual(m.use_count, 0)
            self.assertIsNone(m.last_used_at)
            got = s.get(m.id)
            assert got is not None
            self.assertEqual(
                (got.source_event_id, got.source_provider, got.source_model),
                ("evt_abc", "openai", "gpt-5"),
            )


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
            # Second delete is a no-op (returns False) rather than silently
            # overwriting the original tombstone's timestamp.
            self.assertFalse(s.delete(m.id))

            self.assertTrue(s.undelete(m.id))
            self.assertEqual([x.id for x in s.recall(["topic"])], [m.id])


class EditTest(unittest.TestCase):
    """edit() has three failure modes and one happy path. Cover each."""

    def test_happy_path_replaces_body_and_hints(self) -> None:
        with _TempStore() as s:
            m = s.remember("original", ["a", "b"])
            updated = s.edit(m.id, body="revised", hints=["c"])
            assert updated is not None
            self.assertEqual(updated.body, "revised")
            self.assertEqual(updated.hints, ("c",))

    def test_missing_or_deleted_id_returns_none(self) -> None:
        with _TempStore() as s:
            self.assertIsNone(s.edit(9999, body="x"))
            m = s.remember("live one", [])
            s.delete(m.id)
            self.assertIsNone(s.edit(m.id, body="x"))

    def test_empty_body_is_rejected(self) -> None:
        with _TempStore() as s:
            m = s.remember("keep", [])
            with self.assertRaises(ValueError):
                s.edit(m.id, body="   ")


class SizeCapTest(unittest.TestCase):
    """Size caps protect baseline token usage; every load re-sends every body."""

    def test_body_over_cap_is_rejected_on_remember_and_edit(self) -> None:
        from harness.memory_store import MAX_BODY_CHARS
        with _TempStore() as s:
            big = "x" * (MAX_BODY_CHARS + 1)
            with self.assertRaises(ValueError):
                s.remember(big, [])
            small = s.remember("small", [])
            with self.assertRaises(ValueError):
                s.edit(small.id, body=big)

    def test_aggregate_cap_counts_only_live_bodies(self) -> None:
        # Fill most of the budget, then verify a delete frees space for the
        # next write (soft-deleted rows mustn't count toward the cap).
        from harness.memory_store import MAX_TOTAL_LIVE_CHARS, MAX_BODY_CHARS
        with _TempStore() as s:
            per = MAX_BODY_CHARS
            count = MAX_TOTAL_LIVE_CHARS // per
            ids = [s.remember("x" * per, [f"t{i}"]).id for i in range(count)]
            # One more "x" * per would push us over -- reject.
            with self.assertRaises(ValueError):
                s.remember("x" * per, ["extra"])
            # Delete one; the cap frees up the body's chars.
            s.delete(ids[0])
            s.remember("x" * per, ["now-fits"])  # does not raise


class RecallTest(unittest.TestCase):
    def test_matches_any_hint_and_bumps_usage_only_for_matches(self) -> None:
        # Hits the OR semantics across hints, and the subtle invariant
        # that usage counters only move for memories actually returned.
        with _TempStore() as s:
            a = s.remember("A", ["python", "style"])
            b = s.remember("B", ["review"])
            c = s.remember("C", ["unrelated"])
            got = {m.id for m in s.recall(["style", "review"], now=1000.0)}
            self.assertEqual(got, {a.id, b.id})
            got_c = s.get(c.id)
            assert got_c is not None
            self.assertEqual(got_c.use_count, 0)
            self.assertIsNone(got_c.last_used_at)


if __name__ == "__main__":
    unittest.main()
