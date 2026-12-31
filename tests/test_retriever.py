"""Tests for Chroma Retriever using a deterministic fake embedder."""

from __future__ import annotations

import pytest

from tennisrag.kb import Chunk
from tennisrag.retriever import Retriever


@pytest.mark.parametrize(
    ("query", "expected_title"),
    [
        ("How does scoring and deuce work?", "How scoring works in a game"),
        ("How long is the court net?", "The court"),
        ("What about grass and clay surfaces?", "Playing surfaces"),
    ],
)
def test_retrieve_returns_expected_section(
    sample_chunks: list[Chunk],
    keyword_embedder,
    query: str,
    expected_title: str,
) -> None:
    retriever = Retriever(sample_chunks, embedder=keyword_embedder)
    results = retriever.retrieve(query, k=2)

    assert len(results) == 2
    assert results[0].chunk.title == expected_title
    assert results[0].score <= results[1].score


def test_retrieve_filters_by_threshold(
    sample_chunks: list[Chunk],
    keyword_embedder,
) -> None:
    retriever = Retriever(sample_chunks, embedder=keyword_embedder)

    # Unrelated question shares zero vocabulary tokens with any chunk (L2 distance = 2.0)
    results = retriever.retrieve("Who won the football world cup?", k=2, threshold=1.0)
    assert results == []


def test_retrieve_handles_k_larger_than_corpus(keyword_embedder) -> None:
    chunks = [Chunk(title="Only", content="grass clay")]
    retriever = Retriever(chunks, embedder=keyword_embedder)
    results = retriever.retrieve("grass", k=5)

    assert len(results) == 1
    assert results[0].chunk.title == "Only"


def test_retrieve_on_empty_corpus(keyword_embedder) -> None:
    retriever = Retriever([], embedder=keyword_embedder)
    assert retriever.retrieve("grass", k=2) == []
