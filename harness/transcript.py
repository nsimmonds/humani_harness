from __future__ import annotations

import gzip
import json
import os
import re
import shutil
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

EventKind = Literal[
    "turn", "tool_result", "edit", "compaction", "external_run",
    "truncated", "shell", "scratchpad_summary",
    "memory_load", "memory_write",
    "subagent_spawn", "plan_mode", "scratchpad_rejected",
]


# Scratchpad blocks we wrote earlier (potentially many KB) don't need to be
# re-sent to the model every turn -- the model emitted them as its OWN prior
# reasoning, and AGENTS.md is explicit that scratchpads are not for future-
# turn continuity ("If a rationale matters to future turns, write it down
# in plain text"). We elide them on the way to the adapter while leaving
# the on-disk transcript untouched; `/reveal` reads them from disk when the
# user wants them back. Set HUMANI_KEEP_SCRATCHPAD=1 to disable.
_SCRATCH_RE = re.compile(
    r"<scratchpad>.*?(?:</scratchpad>|\Z)",
    re.DOTALL,
)

def strip_scratchpads(text: str) -> str:
    """Remove scratchpad blocks, including any unterminated trailing block."""
    return _SCRATCH_RE.sub("", text)


# Total rendered size cap for a single tool_result (head + recall suffix).
# Picked large enough to swallow most run_command outputs and short file
# reads whole (so the model doesn't round-trip through recall_tool_result
# for things it would have digested in one pass), small enough that a 30KB
# read_file dump collapses to a hard-bounded 1KB.
_TOOL_RESULT_TOTAL_CHARS = 1024


def _elide_scratchpad(
    content: str,
    summaries: dict[int, dict[str, Any]] | None = None,
) -> str:
    """Replace each <scratchpad>...</scratchpad> block in `content`.

    If `summaries` has an entry keyed by the block's 0-based index with
    `status == "ok"`, the block becomes `[scratchpad summary: <text>]`.
    If status is `too_complex` or `failed` -- or no summary is present --
    we fall back to `[scratchpad elided: N chars]` so the model still sees
    structure and knows something was there.

    An open tag with no close (length-cut turn) elides to end-of-string.
    """
    summaries = summaries or {}
    counter = {"i": 0}

    def _repl(m: re.Match[str]) -> str:
        i = counter["i"]
        counter["i"] += 1
        block = m.group(0)
        inner = block[len("<scratchpad>"):]
        if inner.endswith("</scratchpad>"):
            inner = inner[: -len("</scratchpad>")]
        summ = summaries.get(i)
        if summ and summ.get("status") == "ok":
            return f"[scratchpad summary: {summ.get('summary', '').strip()}]"
        return f"[scratchpad elided: {len(inner)} chars]"

    return _SCRATCH_RE.sub(_repl, content)


def _scratchpad_elision_enabled() -> bool:
    val = os.environ.get("HUMANI_KEEP_SCRATCHPAD", "").strip().lower()
    return val not in ("1", "true", "yes", "on")


_MESSAGE_KIND = "_humani_kind"


def is_memory_load_message(msg: dict[str, Any]) -> bool:
    """Identify a synthesized memory load independently of its wording."""
    return msg.get(_MESSAGE_KIND) == "memory_load"


def without_message_metadata(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove harness-only metadata before handing messages to an adapter."""
    return [{key: value for key, value in msg.items() if key != _MESSAGE_KIND} for msg in messages]


def render_memory_load_event(payload: dict[str, Any]) -> str:
    """How a memory_load event is shown to the model on its next turn.

    Rendered as a plain user-role message so it ages out of context
    naturally alongside normal messages. Includes id + hints + body for
    every memory in the load so the model can reference specific ids
    later (e.g. "memory #3 says X, let me update it").
    """
    reason = payload.get("reason", "")
    memories = payload.get("memories") or []
    header = f"[memory load — {reason}]"
    if not memories:
        return f"{header}\n(no saved memories)"
    lines = [header]
    for m in memories:
        mid = m.get("id", "?")
        body = m.get("body", "")
        hints = m.get("hints") or []
        # Hash ids are globally unique across stores; no scope prefix needed.
        # The `scope` field still rides in the payload for audit, but we
        # don't render it inline -- the hint menu + id is the whole handle.
        hint_str = f" [{', '.join(hints)}]" if hints else ""
        lines.append(f"#{mid}{hint_str} {body}")
    return "\n".join(lines)


def render_shell_event(payload: dict[str, Any]) -> str:
    """How a user-run `!command` is shown to the model on its next turn.

    ANSI escape sequences are stripped so model context is clean; the raw
    bytes stay in the transcript event payload for human review.
    """
    from .ui import strip_ansi

    return (
        "[The user ran a shell command directly in the REPL]\n"
        f"$ {payload['command']}\n"
        f"exit_code={payload['exit_code']}\n"
        f"stdout:\n{strip_ansi(payload['stdout'])}\n"
        f"stderr:\n{strip_ansi(payload['stderr'])}"
    )


@dataclass
class TranscriptEvent:
    event_id: str
    session_id: str
    kind: EventKind
    timestamp: float
    payload: dict[str, Any]
    provider: str | None = None
    model: str | None = None


class TranscriptStore:
    def __init__(self, path: Path, session_id: str | None = None) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id or self._existing_session_id() or uuid.uuid4().hex[:12]

    def _existing_session_id(self) -> str | None:
        """Session id of the last event in an existing file, so resumed sessions keep their id."""
        if not self.path.is_file():
            return None
        last: str | None = None
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    last = line
        if last is None:
            return None
        try:
            return json.loads(last).get("session_id")
        except json.JSONDecodeError:
            return None

    def append(
        self,
        kind: EventKind,
        payload: dict[str, Any],
        *,
        provider: str | None = None,
        model: str | None = None,
    ) -> TranscriptEvent:
        event = TranscriptEvent(
            event_id=uuid.uuid4().hex,
            session_id=self.session_id,
            kind=kind,
            timestamp=time.time(),
            payload=payload,
            provider=provider,
            model=model,
        )
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(event), ensure_ascii=False) + "\n")
        return event

    def _archive_paths(self) -> list[Path]:
        """Archived prefixes for this session, oldest first.

        Archives are named `<session>.jsonl.<N>.gz` with an increasing N, so
        a plain lexicographic sort would put `.10` before `.2`; sort on the
        numeric suffix instead.
        """
        by_num: list[tuple[int, Path]] = []
        for p in self.path.parent.glob(self.path.name + ".*.gz"):
            suffix = p.name[len(self.path.name) + 1 : -len(".gz")]
            if suffix.isdigit():
                by_num.append((int(suffix), p))
        by_num.sort()
        return [p for _, p in by_num]

    def _next_archive_path(self) -> Path:
        existing = self._archive_paths()
        n = 1
        if existing:
            last = existing[-1].name[len(self.path.name) + 1 : -len(".gz")]
            n = int(last) + 1
        return self.path.parent / f"{self.path.name}.{n}.gz"

    def archive_prefix(self, *, before_event_id: str | None = None) -> Path | None:
        """Gzip everything from the start of the live file up to the cut point.

        The cut point is the line carrying `before_event_id` (exclusive) when
        given, otherwise every line currently in the live file is archived.
        The live file is rewritten to contain only the remainder, so it stays
        small and `append()` stays cheap. Returns the archive path, or None if
        there was nothing to archive.
        """
        lines: list[str] = []
        if self.path.is_file():
            with self.path.open("r", encoding="utf-8") as fh:
                lines = [ln for ln in fh if ln.strip()]
        if not lines:
            return None

        cut = len(lines)
        if before_event_id is not None:
            cut = 0
            found = False
            for i, ln in enumerate(lines):
                try:
                    rec = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if rec.get("event_id") == before_event_id:
                    cut = i
                    found = True
                    break
            if not found:
                return None
        if cut == 0:
            return None

        archive = self._next_archive_path()
        with gzip.open(archive, "wt", encoding="utf-8") as gz:
            gz.writelines(lines[:cut])
        with self.path.open("w", encoding="utf-8") as fh:
            fh.writelines(lines[cut:])
        return archive

    def _read_events_from(self, path: Path, *, compressed: bool) -> list[TranscriptEvent]:
        out: list[TranscriptEvent] = []
        if not path.exists():
            return out
        opener = (
            (lambda: gzip.open(path, "rt", encoding="utf-8"))
            if compressed
            else (lambda: path.open("r", encoding="utf-8"))
        )
        with opener() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(TranscriptEvent(**json.loads(line)))
                except json.JSONDecodeError:
                    continue
        return out

    def live_events(self) -> list[TranscriptEvent]:
        """Events in the live file only -- no archive decompression.

        The live file is the working tail: everything after the most recent
        compaction checkpoint (the checkpoint itself is the first line once
        archive_prefix() has run). This is what active context is built from;
        historical readers use `events()` instead.
        """
        return self._read_events_from(self.path, compressed=False)

    def events(self) -> list[TranscriptEvent]:
        """All events for this session, oldest first: archives then live file.

        Archives hold prefixes cut off at compaction time. Merging them back
        here keeps historical readers (`/reveal`, `/fork`, summary lookup,
        event counts) seeing the full history unchanged. `active_messages`
        deliberately does NOT use this -- it reads `live_events()` so the
        model's context path never pays for gzip decompression.
        """
        out: list[TranscriptEvent] = []
        for path in self._archive_paths():
            out.extend(self._read_events_from(path, compressed=True))
        out.extend(self.live_events())
        return out

    def active_messages(
        self,
        target_provider: str | None = None,
        *,
        truncate_tool_results: bool = False,
    ) -> list[dict[str, Any]]:
        # Fast path: once a compaction checkpoint is the first event in the
        # live file, everything archived before it is irrelevant to context
        # (the previous loop below would have reset start_idx to right before
        # the last checkpoint anyway). Read only the live file so the model's
        # context path never decompresses archives. Older transcripts without
        # archives still work via the full read.
        live = self.live_events()
        if live and live[0].kind == "compaction":
            all_events = live
        elif self._archive_paths():
            # Archived history is present but no checkpoint leads the live
            # file (e.g. an archive was written without a compaction, or a
            # legacy file). Fall back to the merged view for correctness.
            all_events = self.events()
        else:
            all_events = live
        start_idx = 0
        checkpoint_messages: list[dict[str, Any]] = []
        checkpoint_provider: str | None = None

        for idx, ev in enumerate(all_events):
            if ev.kind == "compaction":
                start_idx = idx + 1
                checkpoint_messages = ev.payload.get("messages", [])
                # The compacting adapter's provider defines the scope of any
                # `reasoning` inside the checkpoint. Messages flowed through
                # active_messages() first, so they were already provider-filtered
                # to this adapter at compaction time.
                checkpoint_provider = ev.provider

        strip_checkpoint_reasoning = (
            target_provider is not None
            and checkpoint_provider is not None
            and checkpoint_provider != target_provider
        )

        elide_scratch = _scratchpad_elision_enabled()

        # Index summaries by source_event_id so an assistant turn's blocks
        # can swap in their summaries (where available) at elision time.
        summaries_by_source: dict[str, dict[int, dict[str, Any]]] = {}
        for ev in all_events:
            if ev.kind != "scratchpad_summary":
                continue
            src = ev.payload.get("source_event_id")
            idx = ev.payload.get("block_index")
            if isinstance(src, str) and isinstance(idx, int):
                summaries_by_source.setdefault(src, {})[idx] = ev.payload

        def _maybe_elide(msg: dict[str, Any], *, event_id: str | None = None) -> dict[str, Any]:
            if not elide_scratch or msg.get("role") != "assistant":
                return msg
            content = msg.get("content")
            if not isinstance(content, str) or "<scratchpad>" not in content:
                return msg
            summaries = summaries_by_source.get(event_id or "", {})
            msg["content"] = _elide_scratchpad(content, summaries)
            return msg

        messages: list[dict[str, Any]] = []
        for msg in checkpoint_messages:
            # Checkpoint messages have no originating event_id (they came from
            # a compaction event's `messages` payload), so they can't carry
            # a summary -- they fall through to the char-count elision.
            copied = dict(msg)
            copied.pop("opaque_reasoning", None)
            if strip_checkpoint_reasoning:
                copied.pop("reasoning", None)
            messages.append(_maybe_elide(copied))

        for ev in all_events[start_idx:]:
            if ev.kind == "turn":
                msg = dict(ev.payload["message"])
                msg.pop("opaque_reasoning", None)
                if target_provider and ev.provider and ev.provider != target_provider:
                    msg.pop("reasoning", None)
                messages.append(_maybe_elide(msg, event_id=ev.event_id))
            elif ev.kind == "shell":
                messages.append({"role": "user", "content": render_shell_event(ev.payload)})
            elif ev.kind == "memory_load":
                # Rendered as a user-role message so normal context aging
                # applies. The system prompt carries only the hint menu;
                # full bodies live here and fall out of attention over time.
                messages.append(
                    {
                        "role": "user",
                        "content": render_memory_load_event(ev.payload),
                        _MESSAGE_KIND: "memory_load",
                    }
                )
            elif ev.kind == "tool_result":
                content = ev.payload["content"]
                tool_call_id = ev.payload["tool_call_id"]
                name = ev.payload["name"]
                # Cap ordinary results, including the recall hint. Recall
                # must return the full stored result, not another preview.
                if (
                    truncate_tool_results
                    and name != "recall_tool_result"
                    and isinstance(content, str)
                    and len(content) > _TOOL_RESULT_TOTAL_CHARS
                ):
                    suffix = (
                        f'\n[results longer than 1KB, pull the the full '
                        f'result into your scratchpad with '
                        f'recall_tool_result(tool_id="{tool_call_id}")]'
                    )
                    head_budget = max(0, _TOOL_RESULT_TOTAL_CHARS - len(suffix))
                    content = content[:head_budget] + suffix
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "name": ev.payload["name"],
                        "content": content,
                        "is_error": ev.payload.get("is_error", False),
                    }
                )
        return heal_orphan_tool_calls(messages)


_ORPHAN_PLACEHOLDER = "[harness: tool call did not complete; synthetic placeholder]"


def heal_orphan_tool_calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fix both directions of tool_use / tool_result mismatch on the wire.

    Anthropic refuses either kind of orphan:
      * `tool_use` with no following `tool_result`  (interrupted dispatch)
      * `tool_result` with no preceding `tool_use`  (compaction truncated
        the assistant turn that issued the call)

    We walk the message stream once, tracking the still-unfulfilled tool_use
    ids. A tool-role message whose id matches a pending tool_use is kept
    verbatim; one that doesn't is converted to a plain user-text message
    (preserving the content, since dropping it would lose real output).
    Any pending tool_use ids outstanding when we hit a non-tool message --
    or the end of the stream -- get a synthetic tool_result. On-disk
    transcript is never touched.
    """
    out: list[dict[str, Any]] = []
    # Ordered list of (tool_use_id, tool_name) still awaiting a tool_result.
    pending: list[tuple[str, str]] = []

    def _flush_pending_as_synthetic_results() -> None:
        for tid, tname in pending:
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": tid,
                    "name": tname,
                    "content": _ORPHAN_PLACEHOLDER,
                    "is_error": True,
                }
            )
        pending.clear()

    for m in messages:
        role = m.get("role")
        if role == "tool":
            tid = m.get("tool_call_id", "")
            match_ix = next(
                (k for k, (pid, _) in enumerate(pending) if pid == tid), None
            )
            if match_ix is not None:
                out.append(m)
                pending.pop(match_ix)
            else:
                # Orphan tool_result: no matching tool_use. Convert to a
                # user message so the content isn't lost -- the model can
                # still see what the tool returned, just without the
                # structured pairing that the API requires.
                content = m.get("content", "")
                tool_name = m.get("name", "")
                label = f"[orphan tool_result from `{tool_name}`]" if tool_name else "[orphan tool_result]"
                out.append({"role": "user", "content": f"{label}\n{content}"})
            continue
        # Non-tool message: close out any pending tool_uses before appending.
        _flush_pending_as_synthetic_results()
        out.append(m)
        if role == "assistant":
            for tc in (m.get("tool_calls") or []):
                pending.append((tc["id"], tc.get("name", "")))
    # End of stream: any remaining pending tool_uses need synthetic results.
    _flush_pending_as_synthetic_results()
    return out


def fork_transcript(
    source: Path,
    up_to_event_id: str | None = None,
    *,
    new_session_id: str | None = None,
) -> Path:
    fork_id = new_session_id or uuid.uuid4().hex[:12]
    dest = source.with_name(f"{fork_id}.jsonl")
    # Read the whole session through the store so any gzipped prefixes from
    # compaction are included; slicing the live file alone would lose history
    # that predates the most recent checkpoint.
    store = TranscriptStore(source, session_id=fork_id)
    events = store.events()
    if up_to_event_id is None:
        if store._archive_paths():
            lines_out: list[str] = []
            for ev in events:
                rec = asdict(ev)
                rec["session_id"] = fork_id
                lines_out.append(json.dumps(rec, ensure_ascii=False) + "\n")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("w", encoding="utf-8") as dst:
                dst.writelines(lines_out)
            return dest
        shutil.copy2(source, dest)
        return dest

    matched = False
    lines_out: list[str] = []
    for ev in events:
        rec = asdict(ev)
        rec["session_id"] = fork_id
        lines_out.append(json.dumps(rec, ensure_ascii=False) + "\n")
        if rec.get("event_id") == up_to_event_id:
            matched = True
            break

    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as dst:
        dst.writelines(lines_out)

    if not matched:
        raise ValueError(f"event_id not found in transcript: {up_to_event_id}")
    return dest
