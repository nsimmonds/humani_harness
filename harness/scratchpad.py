"""Versioned scratchpad framing for live and historical completions."""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

LINE_FRAMING = 1
OPEN = "<scratchpad>"
CLOSE = "</scratchpad>"
_LEGACY = re.compile(r"<scratchpad>(.*?)(?:</scratchpad>|\Z)", re.DOTALL)


class ScratchpadParser:
    """Emit (text/open/body/close, raw text) segments; only LF and CRLF delimit lines.

    Delimiter lines are exact. Whitespace-only leading lines are permitted.
    Only a possible delimiter or a leading blank line needs to be buffered.
    """

    def __init__(self) -> None:
        self.state = "leading"
        self.opened = False
        self._line = ""
        self._body_line = False

    def feed(self, text: str) -> list[tuple[str, str]]:
        segments = []
        pos = 0
        while pos < len(text):
            if self.state == "plain":
                segments.append(("text", text[pos:]))
                break
            end = text.find("\n", pos)
            end = len(text) if end < 0 else end + 1
            piece = text[pos:end]
            pos = end
            if self._body_line:
                segments.append(("body", piece))
                self._body_line = piece[-1] != "\n"
                continue
            self._line += piece
            if piece.endswith("\n"):
                segments.extend(self._finish_line())
                continue
            target = OPEN if self.state == "leading" else CLOSE
            if (target.startswith(self._line) or self._line == target + "\r"
                    or (self.state == "leading" and not self._line.strip())):
                continue
            if self.state == "leading":
                self.state = "plain"
                segments.append(("text", self._line))
            else:
                self._body_line = True
                segments.append(("body", self._line))
            self._line = ""
        return segments

    def _finish_line(self) -> list[tuple[str, str]]:
        raw, self._line = self._line, ""
        line = raw.removesuffix("\r\n") if raw.endswith("\r\n") else raw.removesuffix("\n")
        if self.state == "leading":
            if line == OPEN:
                self.opened = True
                self.state = "frame"
                return [("open", raw)]
            if line.strip():
                self.state = "plain"
            return [("text", raw)]
        if line == CLOSE:
            self.state = "plain"
            return [("close", raw)]
        return [("body", raw)]

    def finish(self) -> list[tuple[str, str]]:
        return self._finish_line() if self._line else []


@dataclass(frozen=True)
class ScratchpadBlock:
    start: int
    end: int
    body: str
    line_ending: str = ""


@dataclass(frozen=True)
class ScratchpadFrame:
    blocks: tuple[ScratchpadBlock, ...] = ()
    opened: bool = False
    malformed: bool = False

    def render(self, text: str, replacement: Callable[[int, str], str] | None = None) -> str:
        parts = []
        pos = 0
        for index, block in enumerate(self.blocks):
            parts.append(text[pos:block.start])
            if replacement is not None:
                parts.append(replacement(index, block.body) + block.line_ending)
            pos = block.end
        parts.append(text[pos:])
        return "".join(parts)


def parse_scratchpad(text: str, framing: int | None = LINE_FRAMING) -> ScratchpadFrame:
    if framing is None:
        blocks = tuple(ScratchpadBlock(m.start(), m.end(), m[1]) for m in _LEGACY.finditer(text))
        return ScratchpadFrame(blocks, bool(blocks))
    if framing != LINE_FRAMING:
        return ScratchpadFrame()  # Unknown framing: never discard text.
    parser = ScratchpadParser()
    pos = start = body_start = 0
    for kind, raw in parser.feed(text) + parser.finish():
        if kind == "open":
            start, body_start = pos, pos + len(raw)
        if kind == "close":
            ending = "\r\n" if raw.endswith("\r\n") else "\n" if raw.endswith("\n") else ""
            block = ScratchpadBlock(start, pos + len(raw), text[body_start:pos], ending)
            return ScratchpadFrame((block,), opened=True)
        pos += len(raw)
    return ScratchpadFrame(opened=parser.opened, malformed=parser.opened)
