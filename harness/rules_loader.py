from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_RULE_FILENAMES = ("AGENTS.md", "bootstrap.md", "CLAUDE.md")


@dataclass
class RuleDocument:
    source: Path
    scope: str  # "global" | "repo" | "subdir"
    content: str


class RulesLoader:
    def __init__(
        self,
        repo_root: Path,
        global_dir: Path | None = None,
        filenames: tuple[str, ...] = DEFAULT_RULE_FILENAMES,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.global_dir = global_dir.resolve() if global_dir else None
        self.filenames = filenames

    def load(self, touched_paths: list[Path] | None = None) -> list[RuleDocument]:
        docs: list[RuleDocument] = []
        seen_sources: set[Path] = set()

        def add_doc(p: Path, scope: str) -> None:
            resolved = p.resolve()
            if resolved in seen_sources or not resolved.is_file():
                return
            seen_sources.add(resolved)
            docs.append(RuleDocument(resolved, scope, resolved.read_text(encoding="utf-8")))

        if self.global_dir and self.global_dir.exists():
            for name in self.filenames:
                add_doc(self.global_dir / name, "global")

        for name in self.filenames:
            add_doc(self.repo_root / name, "repo")

        seen_dirs: set[Path] = set()
        for raw_path in touched_paths or []:
            resolved = (raw_path if raw_path.is_absolute() else (self.repo_root / raw_path)).resolve()
            cur = resolved if resolved.is_dir() else resolved.parent
            chain: list[Path] = []
            while cur != self.repo_root and self.repo_root in cur.parents:
                chain.append(cur)
                cur = cur.parent
            for d in reversed(chain):
                if d in seen_dirs:
                    continue
                seen_dirs.add(d)
                for name in self.filenames:
                    add_doc(d / name, "subdir")

        return docs

    def render_system_block(self, touched_paths: list[Path] | None = None) -> str:
        docs = self.load(touched_paths)
        if not docs:
            return ""
        parts = [
            f"<!-- rule source: {doc.source} (scope={doc.scope}) -->\n{doc.content.strip()}"
            for doc in docs
        ]
        return "\n\n---\n\n".join(parts)
