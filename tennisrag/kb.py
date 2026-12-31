"""Load and chunk Markdown knowledge bases by level-2 (##) headings."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_H2_PATTERN = re.compile(r"^##\s+(.+?)\s*$")
_FENCE_PATTERN = re.compile(r"^(`{3,}|~{3,})")


@dataclass(frozen=True)
class Chunk:
    """A single ## section from a Markdown knowledge base."""

    title: str
    content: str

    @property
    def text(self) -> str:
        """Section title followed by its content, used for embedding and display."""
        if self.content:
            return f"{self.title}. {self.content}"
        return self.title


def split_markdown(markdown_text: str) -> list[Chunk]:
    """Split Markdown text into one Chunk per ``##`` heading.

    Text before the first ``##`` heading is dropped. ``###`` and deeper
    headings stay inside their parent ``##`` section. Fenced code blocks are
    ignored when scanning for headings.
    """
    chunks: list[Chunk] = []
    current_title: str | None = None
    body_lines: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    def _flush() -> None:
        if current_title is not None:
            content = "\n".join(body_lines).strip()
            chunks.append(Chunk(title=current_title, content=content))

    for raw_line in markdown_text.splitlines():
        line = raw_line.rstrip()
        fence_match = _FENCE_PATTERN.match(line.lstrip())
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
            if current_title is not None:
                body_lines.append(line)
            continue

        if not in_fence:
            heading_match = _H2_PATTERN.match(line)
            if heading_match:
                _flush()
                current_title = heading_match.group(1).strip()
                body_lines = []
                continue

        if current_title is not None:
            body_lines.append(line)

    _flush()
    return chunks


def load_chunks(path: str | Path) -> list[Chunk]:
    """Read a UTF-8 Markdown file and split it into section chunks."""
    kb_path = Path(path)
    if not kb_path.exists():
        raise FileNotFoundError(f"Knowledge base file not found: {kb_path}")
    text = kb_path.read_text(encoding="utf-8")
    return split_markdown(text)
