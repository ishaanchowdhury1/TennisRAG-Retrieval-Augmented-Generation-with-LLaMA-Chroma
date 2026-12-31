"""Offline tests for eval/ dataset integrity, BM25, RRF, and threshold tuning."""

from __future__ import annotations

from pathlib import Path

from eval.run_eval import (
    BM25Retriever,
    Question,
    evaluate_refusal,
    load_questions,
    reciprocal_rank_fusion,
    tokenize,
    tune_threshold,
)
from tennisrag.kb import Chunk, load_chunks
from tennisrag.retriever import RetrievedChunk


def test_questions_file_is_valid_and_matches_kb() -> None:
    root = Path(__file__).resolve().parent.parent
    chunks = load_chunks(root / "tennis_details.md")
    questions = load_questions(root / "eval" / "questions.json")

    titles = {chunk.title for chunk in chunks}
    assert len(chunks) == 20
    assert len(questions) >= 40

    ids = [q.id for q in questions]
    assert len(ids) == len(set(ids))

    splits = {q.split for q in questions}
    assert splits == {"dev", "test"}

    for q in questions:
        if q.answerable:
            assert q.expected_section in titles
        else:
            assert q.expected_section is None


def test_tokenize_lowercases_and_filters_stopwords_and_years() -> None:
    tokens = tokenize("Who won the 2022 Wimbledon final in London, and a 52-week ranking?")

    assert tokens == ["won", "wimbledon", "final", "london", "52", "week", "ranking"]
    assert "the" not in tokens
    assert "who" not in tokens
    assert "2022" not in tokens
    assert "a" not in tokens


def test_bm25_retriever_ranks_relevant_chunk_first(sample_chunks: list[Chunk]) -> None:
    retriever = BM25Retriever(sample_chunks)
    results = retriever.retrieve("clay grass surfaces")

    assert results[0].chunk.title == "Playing surfaces"
    assert results[0].score > results[-1].score


def test_reciprocal_rank_fusion_combines_rankings() -> None:
    a = Chunk(title="A", content="alpha")
    b = Chunk(title="B", content="beta")
    c = Chunk(title="C", content="gamma")

    r1 = [RetrievedChunk(b, 0.1), RetrievedChunk(a, 0.2), RetrievedChunk(c, 0.9)]
    r2 = [RetrievedChunk(a, 5.0), RetrievedChunk(b, 3.0), RetrievedChunk(c, 0.0)]

    fused = reciprocal_rank_fusion([r1, r2], rrf_k=60)
    # A and B both appear at ranks 1 and 2 across the two lists, ahead of C (rank 3 twice)
    assert {fused[0].chunk.title, fused[1].chunk.title} == {"A", "B"}
    assert fused[2].chunk.title == "C"
    assert fused[0].score == fused[1].score
    assert fused[0].score > fused[2].score


def test_tune_threshold_minimizes_dev_errors() -> None:
    dev = [
        Question("1", "dev", True, "A", "q1"),
        Question("2", "dev", True, "A", "q2"),
        Question("3", "dev", False, None, "q3"),
        Question("4", "dev", False, None, "q4"),
    ]
    scores = {"1": 0.4, "2": 0.6, "3": 1.2, "4": 1.4}
    thr, metrics = tune_threshold(dev, scores, [0.5, 0.8, 1.0, 1.3], lower_is_closer=True)

    assert metrics.total_errors == 0
    assert 0.6 <= thr <= 1.2
    check = evaluate_refusal(dev, scores, thr, lower_is_closer=True)
    assert check.false_refusals == 0
    assert check.false_answers == 0
