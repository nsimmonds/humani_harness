from __future__ import annotations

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

    def events(self) -> list[TranscriptEvent]:
        if not self.path.exists():
            return []
        out: list[TranscriptEvent] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                out.append(TranscriptEvent(**json.loads(line)))
        return out

    def active_messages(self, target_provider: str | None = None) -> list[dict[str, Any]]:
        all_events = self.events()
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
            elif ev.kind == "tool_result":
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": ev.payload["tool_call_id"],
                        "name": ev.payload["name"],
                        "content": ev.payload["content"],
                        "is_error": ev.payload.get("is_error", False),
                    }
                )
        return heal_orphan_tool_calls(messages)


_ORPHAN_PLACEHOLDER = "[harness: tool call did not complete; synthetic placeholder]"


def heal_orphan_tool_calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Insert a synthetic tool_result for any tool_use that isn't followed by
    a matching tool_result.

    Anthropic refuses a transcript where a `tool_use` block has no
    corresponding `tool_result` right after:

        400 messages.N: `tool_use` ids were found without `tool_result`
        blocks immediately after

    That can happen if the dispatch loop was interrupted (Ctrl-C, OS error,
    a bug in a tool handler) between appending the assistant turn and
    appending its tool_results. Rather than refusing to continue, we patch
    the in-memory message list so the wire payload is valid; the transcript
    on disk is left untouched (append-only invariant preserved).

    Walks the list left-to-right. For each assistant message with tool_calls,
    collect the ids of tool-role messages that follow (until the next
    non-tool message). Any tool_call id not seen in that run gets a
    synthetic tool_result appended at the end of the run.
    """
    out: list[dict[str, Any]] = []
    i = 0
    while i < len(messages):
        m = messages[i]
        out.append(m)
        if m.get("role") != "assistant" or not m.get("tool_calls"):
            i += 1
            continue

        tool_calls = m["tool_calls"] or []
        expected: list[tuple[str, str]] = [
            (tc["id"], tc.get("name", "")) for tc in tool_calls
        ]
        j = i + 1
        seen: set[str] = set()
        while j < len(messages) and messages[j].get("role") == "tool":
            out.append(messages[j])
            seen.add(messages[j].get("tool_call_id", ""))
            j += 1

        for eid, ename in expected:
            if eid not in seen:
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": eid,
                        "name": ename,
                        "content": _ORPHAN_PLACEHOLDER,
                        "is_error": True,
                    }
                )
        i = j
    return out


def fork_transcript(
    source: Path,
    up_to_event_id: str | None = None,
    *,
    new_session_id: str | None = None,
) -> Path:
    fork_id = new_session_id or uuid.uuid4().hex[:12]
    dest = source.with_name(f"{fork_id}.jsonl")
    if up_to_event_id is None:
        shutil.copy2(source, dest)
        return dest

    matched = False
    lines_out: list[str] = []
    with source.open("r", encoding="utf-8") as src:
        for line in src:
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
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
