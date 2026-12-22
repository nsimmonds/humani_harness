"""Eager scratchpad summarization via a local Ollama server.

Called from `core_loop.step()` right after an assistant turn is appended.
For each `<scratchpad>...</scratchpad>` block in the assistant content that's
large enough to be worth summarizing, posts a short summary request to the
local Ollama server and writes a `scratchpad_summary` transcript event
referencing the source turn's event_id and the block index.

`active_messages` reads those events on subsequent turns and substitutes the
summary for the full block, so the model doesn't keep re-paying input tokens
on the same thinking trace.

Design notes:
  * Synchronous but eager: the summary runs while the user is already reading
    the turn they just got back, not during the next turn's build. The next
    `active_messages` call is then instant.
  * Idempotent: if a `scratchpad_summary` event already exists for a given
    source+block, we don't recompute. That covers `/reload` and session
    resume, too -- no double-summarization.
  * Graceful fallback: Ollama unreachable, timeout, 404 model-not-found, or
    an empty response all record a `status="failed"` event so we don't retry
    every turn. active_messages falls back to the char-count elision when
    status != "ok".
  * HUMANI_SCRATCHPAD_SUMMARY=0 disables (default on).
  * HUMANI_SUMMARY_MODEL overrides the model used for summarization.
  * SKIP_THRESHOLD_CHARS: blocks shorter than this are left to the
    char-count elision -- summarizing tiny thoughts isn't worth the latency.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from .transcript import TranscriptStore, _SCRATCH_RE


SKIP_THRESHOLD_CHARS = 1024
TOO_COMPLEX_SENTINEL = "too complex to summarize"
_SUMMARY_TIMEOUT_SECONDS = 60.0
_SUMMARY_MAX_TOKENS = 200

_PROMPT = (
    "Summarize the following internal reasoning in one short paragraph "
    "(2-3 sentences). Focus on the decision made and why; omit filler. "
    "Respond with ONLY the paragraph, no preamble.\n\n"
    "If the content is multi-topic, nonsensical, or genuinely cannot be "
    "summarized in one paragraph, respond with EXACTLY this text and "
    "nothing else:\n"
    f"{TOO_COMPLEX_SENTINEL}\n\n"
    "---\n\n"
    "{content}"
)


def summary_enabled() -> bool:
    val = (os.environ.get("HUMANI_SCRATCHPAD_SUMMARY") or "").strip().lower()
    return val not in ("0", "false", "no", "off")


def _summary_model(current_backend: str, current_model: str) -> str:
    override = (os.environ.get("HUMANI_SUMMARY_MODEL") or "").strip()
    if override:
        return override
    if current_backend == "ollama":
        return current_model
    return "qwen3:8b"


def _ollama_host() -> str:
    host = (os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
    if "://" not in host:
        host = f"http://{host}"
    return host


def _extract_scratchpad_bodies(content: str) -> list[tuple[int, str]]:
    """Return [(block_index, body), ...] for each scratchpad in `content`.

    `body` excludes the surrounding tags. An unterminated open tag yields
    everything after it (same convention as the elision regex).
    """
    out: list[tuple[int, str]] = []
    for i, m in enumerate(_SCRATCH_RE.finditer(content)):
        block = m.group(0)
        body = block[len("<scratchpad>"):]
        if body.endswith("</scratchpad>"):
            body = body[: -len("</scratchpad>")]
        out.append((i, body))
    return out


def _request_summary(body: str, model: str, host: str) -> tuple[str, str]:
    """Ask Ollama for a one-paragraph summary. Returns (status, text).

    status: "ok" | "too_complex" | "failed"
    text:   the summary text (ok), the sentinel (too_complex), or the
            error detail (failed).
    """
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": _PROMPT.format(content=body)}],
        "stream": False,
        "think": False,
        "options": {"num_predict": _SUMMARY_MAX_TOKENS},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{host}/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=_SUMMARY_TIMEOUT_SECONDS) as resp:
            doc = json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, TimeoutError) as exc:
        return "failed", f"request failed: {exc}"
    except json.JSONDecodeError as exc:
        return "failed", f"malformed response: {exc}"

    text = ((doc.get("message") or {}).get("content") or "").strip()
    if not text:
        return "failed", "empty response"
    # Models sometimes add a trailing period or prefix the sentinel with
    # filler. Accept any response that STARTS with the sentinel line.
    first_line = text.splitlines()[0].strip().rstrip(".").lower()
    if first_line == TOO_COMPLEX_SENTINEL:
        return "too_complex", TOO_COMPLEX_SENTINEL
    return "ok", text


def summarize_assistant_turn(
    store: TranscriptStore,
    source_event_id: str,
    content: str,
    *,
    current_backend: str,
    current_model: str,
) -> None:
    """Compute summaries for an assistant turn's scratchpads and persist them.

    No-op if disabled, if `content` has no scratchpad, if every block is
    under the skip threshold, or if summaries already exist for every
    processed block. Never raises; failures are recorded as events.
    """
    if not summary_enabled():
        return
    if not isinstance(content, str) or "<scratchpad>" not in content:
        return

    blocks = _extract_scratchpad_bodies(content)
    if not blocks:
        return

    existing = {
        (e.payload.get("source_event_id"), e.payload.get("block_index"))
        for e in store.events()
        if e.kind == "scratchpad_summary"
    }
    model = _summary_model(current_backend, current_model)
    host = _ollama_host()

    for idx, body in blocks:
        if (source_event_id, idx) in existing:
            continue
        if len(body) < SKIP_THRESHOLD_CHARS:
            continue
        status, text = _request_summary(body, model, host)
        store.append(
            "scratchpad_summary",
            {
                "source_event_id": source_event_id,
                "block_index": idx,
                "raw_len": len(body),
                "status": status,
                "summary": text,
            },
            provider="ollama",
            model=model,
        )
