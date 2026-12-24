from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest import mock

from harness.adapters.base import ToolCall, TurnResult
from harness.adapters.mock_adapter import MockAdapter
from harness.core_loop import HarnessLoop
from harness.rules_loader import RulesLoader
from harness.sandbox import CommandRunner
from harness.tool_result_store import ToolResultStore
from harness.transcript import TranscriptStore


@unittest.skipUnless(shutil.which("rg"), "ripgrep is required for repository search")
class RepoGrepTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "repo"
        self.root.mkdir()
        self.session = Path(temp.name) / "sessions" / "s.jsonl"

    def _write(self, path: str, text: str) -> None:
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")

    def _loop(self, *, adapter=None, tool_result_store=None, session=None) -> HarnessLoop:
        # An approval-dependent or shell-based implementation must fail rather
        # than succeeding via the permissive defaults of a test environment.
        def reject_approval(_command):
            self.fail("native repository search asked for shell approval")

        runner = CommandRunner(self.root)
        runner.run = mock.Mock(side_effect=AssertionError("repo_grep invoked a shell"))
        return HarnessLoop(
            repo_root=self.root,
            adapter=adapter if adapter is not None else MockAdapter([]),
            transcript=TranscriptStore(session or self.session),
            rules_loader=RulesLoader(self.root),
            runner=runner,
            approve_command=reject_approval,
            tool_result_store=tool_result_store,
        )

    def _call(self, loop: HarnessLoop, name: str, **arguments) -> dict:
        result, is_error = loop._dispatch_tool(name, arguments)
        self.assertFalse(is_error, result)
        self.assertLessEqual(len(result), 1800, result)
        return json.loads(result)

    def _error(self, loop: HarnessLoop, name: str, **arguments) -> None:
        result, is_error = loop._dispatch_tool(name, arguments)
        self.assertTrue(is_error, result)

    def test_literal_search_discovery_filter_and_pagination(self) -> None:
        self._write("src/first file.py", "a.b a.b\naxb\nA.B\na.b again\n")
        self._write("src/second.py", "ignored\na.b\n")
        self._write("tests/other.py", "a.b\n")
        loop = self._loop()
        summary = self._call(loop, "repo_grep", pattern="a.b", path="src")
        self.assertIs(summary["complete"], True)
        self.assertIsNone(summary["cap_reason"])
        self.assertEqual(summary["match_count"], 3)  # matching lines, not occurrences
        self.assertEqual(summary["file_count"], 2)
        self.assertEqual(
            {f["path"]: f["match_count"] for f in summary["files"]},
            {"src/first file.py": 2, "src/second.py": 1},
        )
        search_id = summary["search_id"]
        page = self._call(loop, "grep_results", search_id=search_id, limit=1)
        self.assertEqual(page["search_id"], search_id)
        self.assertIs(page["complete"], True)
        self.assertIsNone(page["cap_reason"])
        self.assertEqual(page["match_count"], 3)
        self.assertEqual(len(page["results"]), 1)
        all_rows = list(page["results"])
        offset = page["next_offset"]
        self.assertEqual(offset, 1)
        while offset is not None:
            page = self._call(loop, "grep_results", search_id=search_id, offset=offset, limit=1)
            self.assertEqual(page["match_count"], 3)
            all_rows.extend(page["results"])
            self.assertTrue(page["next_offset"] is None or page["next_offset"] > offset)
            offset = page["next_offset"]
        self.assertEqual(
            {(r["path"], r["line"], r["text"].rstrip("\n")) for r in all_rows},
            {("src/first file.py", 1, "a.b a.b"),
             ("src/first file.py", 4, "a.b again"),
             ("src/second.py", 2, "a.b")},
        )
        self.assertEqual(len(all_rows), 3)
        page = self._call(loop, "grep_results", search_id=search_id, path="src/first file.py")
        self.assertEqual(page["match_count"], 2)
        self.assertEqual({r["line"] for r in page["results"]}, {1, 4})
        self.assertIsNone(page["next_offset"])

    def test_search_stores_all_rows_and_pages_survive_loop_recreation(self) -> None:
        # The raw matching text alone exceeds CommandRunner's 16K output cap.
        lines = [f"needle {i:04d} " + "x" * 180 for i in range(1, 121)]
        self.assertGreater(len("\n".join(lines)), 16_000)
        self._write("large.py", "\n".join(lines) + "\n")
        loop = self._loop()
        summary = self._call(loop, "repo_grep", pattern="needle")
        self.assertEqual(summary["match_count"], len(lines))
        self.assertEqual(summary["file_count"], 1)
        self.assertTrue(self.session.with_suffix(".jsonl.grep.db").exists())
        search_id = summary["search_id"]
        # Reopening the loop simulates resume/reload. Search results remain
        # a snapshot rather than silently reflecting later workspace edits.
        self._write("large.py", "needle changed\n")
        loop = self._loop()
        recovered = []
        offset = 0
        while offset is not None:
            page = self._call(loop, "grep_results", search_id=search_id, offset=offset, limit=100)
            self.assertEqual(page["match_count"], len(lines))
            self.assertTrue(page["results"])
            recovered.extend(page["results"])
            self.assertTrue(page["next_offset"] is None or page["next_offset"] > offset)
            offset = page["next_offset"]
        self.assertEqual(len(recovered), len(lines))
        self.assertEqual({r["line"] for r in recovered}, set(range(1, 121)))
        self.assertTrue(all(r["text"].startswith(f"needle {r['line']:04d}") for r in recovered))
        self.assertTrue(all(r["path"] == "large.py" for r in recovered))
        other_session = self._loop(session=self.session.with_name("other.jsonl"))
        self._error(other_session, "grep_results", search_id=search_id)

    def test_no_matches_and_single_file_search(self) -> None:
        self._write("target.txt", "-literal\nother\n")
        self._write("other.txt", "-literal\n")
        loop = self._loop()
        summary = self._call(loop, "repo_grep", pattern="-literal", path="target.txt")
        self.assertEqual(summary["match_count"], 1)
        page = self._call(loop, "grep_results", search_id=summary["search_id"])
        self.assertEqual(page["results"][0]["path"], "target.txt")
        self.assertEqual(page["results"][0]["line"], 1)
        empty = self._call(loop, "repo_grep", pattern="absent")
        self.assertEqual(empty["match_count"], 0)
        self.assertEqual(empty["file_count"], 0)
        self.assertEqual(empty["files"], [])
        page = self._call(loop, "grep_results", search_id=empty["search_id"])
        self.assertEqual(page["match_count"], 0)
        self.assertEqual(page["results"], [])
        self.assertIsNone(page["next_offset"])

    def test_match_beyond_preview_keeps_full_line_in_sqlite(self) -> None:
        line = "x" * 500 + "needle_beyond_preview" + "y" * 500
        self._write("long.txt", "first line\n" + line + "\n")
        loop = self._loop()
        summary = self._call(loop, "repo_grep", pattern="needle_beyond_preview")
        self.assertEqual(summary["match_count"], 1)
        result = self._call(loop, "grep_results", search_id=summary["search_id"])
        row = result["results"][0]
        self.assertEqual(row["path"], "long.txt")
        self.assertEqual(row["line"], 2)
        self.assertTrue(row["text_truncated"])
        self.assertIn("needle_beyond_preview", row["text"])
        with closing(sqlite3.connect(self.session.with_suffix(".jsonl.grep.db"))) as db:
            stored = db.execute(
                "SELECT text FROM matches WHERE search_id = ?", (summary["search_id"],),
            ).fetchone()[0]
        self.assertEqual(stored, line)

    def test_escaped_control_characters_fit_page_budget(self) -> None:
        # JSON string escaping expands each control byte to six characters.
        # The filename contributes additional serialized length, enough to
        # exceed the transcript cap even when the raw preview is only 300 chars.
        path = "n" * 220 + ".txt"
        self._write(path, "needle " + "\x01" * 300 + "\n")
        loop = self._loop()
        summary = self._call(loop, "repo_grep", pattern="needle", path=path)
        result = self._call(loop, "grep_results", search_id=summary["search_id"])
        self.assertEqual(result["match_count"], 1)
        self.assertEqual(result["results"][0]["path"], path)
        self.assertTrue(result["results"][0]["text"].startswith("needle "))
        self.assertTrue(result["results"][0]["text_truncated"])
        self.assertIsNone(result["next_offset"])

    def test_explicit_file_named_dash_is_not_stdin(self) -> None:
        self._write("-", "needle in dash file\n")
        self._write("elsewhere.txt", "needle somewhere else\n")
        loop = self._loop()
        summary = self._call(loop, "repo_grep", pattern="needle", path="-")
        self.assertEqual(summary["match_count"], 1)
        result = self._call(loop, "grep_results", search_id=summary["search_id"])
        self.assertEqual(result["results"][0]["path"], "-")
        self.assertEqual(result["results"][0]["text"], "needle in dash file")

    def test_search_caps_persist_matching_prefix_and_report_incomplete(self) -> None:
        self._write("long.txt", "\n".join(f"needle {i:04d} " + "x" * 80 for i in range(1, 31)) + "\n")
        loop = self._loop()
        for cap_name, cap in (
            ("_MAX_MATCHES", 3),
            ("_MAX_STORED_BYTES", 480),
            ("_MAX_RAW_BYTES", 1400),
        ):
            with self.subTest(cap_name=cap_name), mock.patch(f"harness.repo_grep.{cap_name}", cap):
                summary = self._call(loop, "repo_grep", pattern="needle", path="long.txt")
                self.assertIs(summary["complete"], False)
                self.assertIsInstance(summary["cap_reason"], str)
                self.assertTrue(summary["cap_reason"])
                total = summary["match_count"]
                self.assertGreater(total, 0)
                self.assertLess(total, 30)
                if cap_name == "_MAX_MATCHES":
                    self.assertEqual(total, cap)
                offset = 0
                rows = []
                while offset is not None:
                    page = self._call(loop, "grep_results", search_id=summary["search_id"], offset=offset)
                    self.assertIs(page["complete"], False)
                    self.assertEqual(page["cap_reason"], summary["cap_reason"])
                    self.assertEqual(page["match_count"], total)
                    self.assertTrue(page["results"])
                    rows.extend(page["results"])
                    self.assertTrue(page["next_offset"] is None or page["next_offset"] > offset)
                    offset = page["next_offset"]
                self.assertEqual([r["line"] for r in rows], list(range(1, total + 1)))
        summary = self._call(loop, "repo_grep", pattern="needle", path="long.txt")
        self.assertIs(summary["complete"], True)
        self.assertIsNone(summary["cap_reason"])
        self.assertEqual(summary["match_count"], 30)

    def test_search_retention_evicts_oldest_and_their_rows(self) -> None:
        self._write("source.txt", "needle\nother\nthird\n")
        loop = self._loop()
        with mock.patch("harness.repo_grep._MAX_SEARCHES", 2):
            search_ids = [self._call(loop, "repo_grep", pattern=pattern)["search_id"]
                          for pattern in ("needle", "other", "third")]
        self._error(loop, "grep_results", search_id=search_ids[0])
        for search_id in search_ids[1:]:
            page = self._call(loop, "grep_results", search_id=search_id)
            self.assertEqual(page["match_count"], 1)
        with closing(sqlite3.connect(self.session.with_suffix(".jsonl.grep.db"))) as db:
            ids = {row[0] for row in db.execute("SELECT search_id FROM searches")}
            row_ids = {row[0] for row in db.execute("SELECT search_id FROM matches")}
        self.assertEqual(ids, set(search_ids[1:]))
        self.assertEqual(row_ids, ids)

    def test_oversized_nested_path_keeps_valid_page_and_pagination_progress(self) -> None:
        path = "/".join(["nested" + str(i) + "n" * 195 for i in range(11)] + ["target.txt"])
        self.assertGreater(len(path), 2000)
        # Exercise the actual ingestion and paging without depending on PATH_MAX.
        records = [
            {
                "type": "match",
                "data": {
                    "path": {"text": path},
                    "line_number": number,
                    "lines": {"text": text},
                    "submatches": [{"start": 0}],
                },
            }
            for number, text in enumerate(("needle once\n", "needle again\n"), 1)
        ]
        raw = "\n".join(json.dumps(record) for record in records).encode("utf-8")
        loop = self._loop()
        with mock.patch("harness.repo_grep._capture_search", return_value=(raw, False)):
            summary = self._call(loop, "repo_grep", pattern="needle")
        self.assertEqual(summary["match_count"], 2)
        page = self._call(loop, "grep_results", search_id=summary["search_id"], limit=1)
        self.assertEqual(page["results"][0]["line"], 1)
        self.assertIs(page["results"][0]["path_truncated"], True)
        self.assertLess(len(page["results"][0]["path"]), len(path))
        self.assertEqual(page["next_offset"], 1)
        page = self._call(loop, "grep_results", search_id=summary["search_id"], offset=1, limit=1)
        self.assertEqual(page["results"][0]["line"], 2)
        self.assertIs(page["results"][0]["path_truncated"], True)
        self.assertIsNone(page["next_offset"])

    def test_rejects_unsafe_paths_and_invalid_arguments(self) -> None:
        self._write("target.txt", "needle\n")
        outside = self.root.parent / "outside.txt"
        outside.write_text("needle outside\n", encoding="utf-8")
        (self.root / "escape.txt").symlink_to(outside)
        loop = self._loop()
        for path in ("../outside.txt", str(outside), "escape.txt", "missing.txt"):
            with self.subTest(path=path):
                self._error(loop, "repo_grep", pattern="needle", path=path)
        for pattern in ("", "first\nsecond", "first\x00second", 123):
            with self.subTest(pattern=pattern):
                self._error(loop, "repo_grep", pattern=pattern)
        found = self._call(loop, "repo_grep", pattern="needle", path="target.txt")
        search_id = found["search_id"]
        self._error(loop, "grep_results", search_id="not-a-search")
        self._error(loop, "grep_results", search_id=search_id, offset=-1)
        self._error(loop, "grep_results", search_id=search_id, offset="one")
        self._error(loop, "grep_results", search_id=search_id, limit=0)
        self._error(loop, "grep_results", search_id=search_id, limit=101)

    def test_complete_pages_visible_to_adapter_with_transcript_truncation(self) -> None:
        self._write("many.py", "\n".join(f"needle {i} " + "ж\"" * 100 for i in range(40)))
        store = ToolResultStore(self.session.with_suffix(".jsonl.tool_results.db"))
        self.addCleanup(store.close)
        test = self

        class PagingAdapter(MockAdapter):
            def __init__(self):
                super().__init__([])
                self.turn = 0

            def complete(self, system_prompt, messages, tools, on_event=None):
                self.turn += 1
                if self.turn == 1:
                    test.assertTrue({"repo_grep", "grep_results"}.issubset({t["name"] for t in tools}))
                    return TurnResult(tool_calls=[ToolCall("s", "repo_grep", {"pattern": "needle"})])
                content = [m["content"] for m in messages if m.get("role") == "tool"][-1]
                test.assertLessEqual(len(content), 2048)
                result = json.loads(content)  # would fail if the transcript renderer truncated it
                if self.turn == 2:
                    test.assertEqual(result["match_count"], 40)
                    return TurnResult(tool_calls=[ToolCall("p", "grep_results", {
                        "search_id": result["search_id"], "limit": 100,
                    })])
                test.assertEqual(result["match_count"], 40)
                test.assertTrue(result["results"])
                test.assertEqual(result["results"][0]["path"], "many.py")
                test.assertTrue(result["results"][0]["text"].startswith("needle"))
                test.assertEqual(result["next_offset"], len(result["results"]))
                return TurnResult(text="saw the bounded page")

        loop = self._loop(adapter=PagingAdapter(), tool_result_store=store)
        self.assertEqual(loop.step("search for needle"), "saw the bounded page")
