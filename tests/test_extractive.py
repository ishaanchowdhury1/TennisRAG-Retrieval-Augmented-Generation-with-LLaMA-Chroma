"""Offline tests for ExtractiveGenerator."""

from __future__ import annotations

import pytest

from tennisrag.generator import ExtractiveGenerator
from tennisrag.kb import Chunk
from tennisrag.rag import REFUSAL_MESSAGE, TennisRAG
from tennisrag.retriever import RetrievedChunk, Retriever


def test_extractive_quotes_most_relevant_sentence_with_citation() -> None:
    chunks = [
        RetrievedChunk(
            chunk=Chunk(
                title="The court",
                content=(
                    "A tennis court is a rectangle 23.77 metres long. "
                    "The net is 0.914 metres high at the centre and 1.07 metres high at the posts."
                ),
            ),
            score=0.35,
        ),
        RetrievedChunk(
            chunk=Chunk(
                title="Playing surfaces",
                content="Main surfaces are grass, clay and hard courts.",
            ),
            score=0.80,
        ),
    ]
    gen = ExtractiveGenerator(max_sentences=1)
    answer = gen.generate("How high is the net at the centre?", chunks)

    assert "0.914 metres high at the centre" in answer
    assert "[The court]" in answer
    assert "23.77" not in answer


def test_extractive_falls_back_to_top_chunk_without_keyword_overlap() -> None:
    chunks = [
        RetrievedChunk(
            chunk=Chunk(
                title="Ace, fault and let",
                content="An ace is an untouched winning serve. A fault misses the box.",
            ),
            score=0.5,
        )
    ]
    gen = ExtractiveGenerator(max_sentences=1)
    answer = gen.generate("zxq wv", chunks)

    assert "An ace is an untouched winning serve." in answer
    assert "[Ace, fault and let]" in answer


def test_extractive_empty_chunks_refuses() -> None:
    gen = ExtractiveGenerator()
    assert gen.generate("Anything?", []) == REFUSAL_MESSAGE


def test_extractive_invalid_max_sentences_raises() -> None:
    with pytest.raises(ValueError):
        ExtractiveGenerator(max_sentences=0)


def test_extractive_integrates_with_tennisrag(sample_chunks: list[Chunk], keyword_embedder) -> None:
    retriever = Retriever(sample_chunks, embedder=keyword_embedder)
    rag = TennisRAG(
        retriever=retriever,
        generator=ExtractiveGenerator(max_sentences=1),
        k=2,
        threshold=1.5,
    )

    answered = rag.answer("Where does deuce happen in scoring?")
    assert answered.refused is False
    assert "Deuce happens at 40-40." in answered.answer
    assert "[How scoring works in a game]" in answered.answer

    refused = rag.answer("cricket world cup")
    assert refused.refused is True
    assert refused.answer == REFUSAL_MESSAGE
