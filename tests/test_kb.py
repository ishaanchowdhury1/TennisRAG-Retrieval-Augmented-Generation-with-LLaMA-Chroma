"""Tests for Markdown knowledge base loading and splitting."""

from __future__ import annotations

from pathlib import Path

import pytest

from tennisrag.kb import Chunk, load_chunks, split_markdown


def test_split_keeps_titles_and_drops_preamble() -> None:
    md = (
        "# Ignored top title\n"
        "Intro text before the first level-two header.\n\n"
        "## Scoring\n"
        "Points go love, 15, 30, 40.\n\n"
        "## The court\n"
        "A court is a rectangle.\n"
    )
    chunks = split_markdown(md)

    assert len(chunks) == 2
    assert chunks[0] == Chunk(title="Scoring", content="Points go love, 15, 30, 40.")
    assert chunks[0].text == "Scoring. Points go love, 15, 30, 40."
    assert chunks[1] == Chunk(title="The court", content="A court is a rectangle.")
    assert all("Ignored top title" not in c.text for c in chunks)
    assert all("Intro text" not in c.text for c in chunks)


def test_split_keeps_subheadings_inside_parent_section() -> None:
    md = (
        "## Grand Slams\n"
        "Four major tournaments.\n"
        "### Wimbledon\n"
        "Played on grass in London.\n"
    )
    chunks = split_markdown(md)

    assert len(chunks) == 1
    assert chunks[0].title == "Grand Slams"
    assert "### Wimbledon" in chunks[0].content
    assert "Played on grass in London." in chunks[0].content


def test_split_ignores_hashes_inside_code_fences() -> None:
    md = (
        "## Example\n"
        "```markdown\n"
        "## Not a section\n"
        "```\n"
        "Still inside Example.\n"
    )
    chunks = split_markdown(md)

    assert len(chunks) == 1
    assert chunks[0].title == "Example"
    assert "## Not a section" in chunks[0].content


def test_load_chunks_reads_file(tmp_path: Path) -> None:
    kb = tmp_path / "kb.md"
    kb.write_text("# Header\n\n## Alpha\nBody one.\n", encoding="utf-8")

    chunks = load_chunks(kb)
    assert chunks == [Chunk(title="Alpha", content="Body one.")]


def test_load_chunks_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_chunks(tmp_path / "does_not_exist.md")


def test_split_empty_section_uses_title_only_text() -> None:
    chunks = split_markdown("## Empty\n\n## Filled\nSome text.")
    assert chunks[0].text == "Empty"
    assert chunks[1].text == "Filled. Some text."
