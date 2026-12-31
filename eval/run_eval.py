"""Evaluate dense (MiniLM + Chroma), BM25, and hybrid (RRF) retrieval.

Usage:
    python eval/run_eval.py
    python eval/run_eval.py --offline
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from rank_bm25 import BM25Okapi

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tennisrag.kb import Chunk, load_chunks
from tennisrag.retriever import MiniLMEmbedder, RetrievedChunk, Retriever

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_YEAR_RE = re.compile(r"^(?:1[89]\d{2}|20\d{2})$")
_ENGLISH_STOPWORDS = frozenset(
    {
        "a", "about", "after", "all", "also", "an", "and", "any", "are", "as",
        "at", "be", "been", "before", "being", "between", "both", "but", "by",
        "can", "could", "did", "do", "does", "during", "each", "for", "from",
        "had", "has", "have", "he", "her", "his", "how", "if", "in", "into",
        "is", "it", "its", "many", "may", "might", "more", "most", "much",
        "must", "not", "of", "on", "only", "or", "other", "over", "same",
        "she", "should", "so", "some", "such", "than", "that", "the", "their",
        "them", "then", "there", "these", "they", "this", "those", "through",
        "to", "too", "under", "up", "very", "was", "we", "were", "what",
        "when", "where", "which", "while", "who", "whom", "why", "will",
        "with", "would", "you", "your",
    }
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer that drops stopwords and bare years.

    Intentionally keeps domain terms such as "match" and "shot" because they
    carry meaning in a tennis corpus; dropping them would overfit to specific
    cross-sport negative questions.
    """
    return [
        token
        for token in _TOKEN_RE.findall(text.lower())
        if len(token) > 1
        and token not in _ENGLISH_STOPWORDS
        and not _YEAR_RE.match(token)
    ]


class BM25Retriever:
    """In-memory BM25Okapi retriever over Chunk objects (higher score = closer)."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        corpus = [tokenize(chunk.text) for chunk in self.chunks]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def retrieve(self, query: str, k: int | None = None) -> list[RetrievedChunk]:
        if not self.chunks or self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(
            zip(self.chunks, scores),
            key=lambda pair: float(pair[1]),
            reverse=True,
        )
        if k is not None:
            ranked = ranked[:k]
        return [
            RetrievedChunk(chunk=chunk, score=float(score))
            for chunk, score in ranked
        ]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[RetrievedChunk]],
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked lists into a single ranking using RRF.

    Each document receives ``sum(1 / (rrf_k + rank))`` across the input lists
    where ``rank`` is 1-indexed. Higher score means a better fused rank.
    """
    scores: dict[str, float] = {}
    chunks_by_title: dict[str, Chunk] = {}

    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            key = item.chunk.title
            chunks_by_title[key] = item.chunk
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)

    fused = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    return [
        RetrievedChunk(chunk=chunks_by_title[title], score=score)
        for title, score in fused
    ]


@dataclass(frozen=True)
class Question:
    id: str
    split: str
    answerable: bool
    expected_section: str | None
    question: str


@dataclass(frozen=True)
class HitMetrics:
    hit1: int
    hit3: int
    total: int

    @property
    def hit1_rate(self) -> float:
        return self.hit1 / self.total if self.total else 0.0

    @property
    def hit3_rate(self) -> float:
        return self.hit3 / self.total if self.total else 0.0


@dataclass(frozen=True)
class RefusalMetrics:
    threshold: float
    false_refusals: int
    answerable_total: int
    false_answers: int
    unanswerable_total: int

    @property
    def total_errors(self) -> int:
        return self.false_refusals + self.false_answers


def load_questions(path: str | Path) -> list[Question]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Question(**item) for item in raw]


def compute_hits(
    questions: Sequence[Question],
    rankings: dict[str, list[RetrievedChunk]],
) -> HitMetrics:
    answerable = [q for q in questions if q.answerable]
    hit1 = 0
    hit3 = 0
    for q in answerable:
        titles = [item.chunk.title for item in rankings[q.id]]
        if titles[:1] == [q.expected_section]:
            hit1 += 1
        if q.expected_section in titles[:3]:
            hit3 += 1
    return HitMetrics(hit1=hit1, hit3=hit3, total=len(answerable))


def evaluate_refusal(
    questions: Sequence[Question],
    scores: dict[str, float],
    threshold: float,
    lower_is_closer: bool,
) -> RefusalMetrics:
    false_refusals = 0
    false_answers = 0
    answerable_total = 0
    unanswerable_total = 0

    for q in questions:
        score = scores[q.id]
        refused = score > threshold if lower_is_closer else score < threshold
        if q.answerable:
            answerable_total += 1
            if refused:
                false_refusals += 1
        else:
            unanswerable_total += 1
            if not refused:
                false_answers += 1

    return RefusalMetrics(
        threshold=threshold,
        false_refusals=false_refusals,
        answerable_total=answerable_total,
        false_answers=false_answers,
        unanswerable_total=unanswerable_total,
    )


def tune_threshold(
    dev_questions: Sequence[Question],
    scores: dict[str, float],
    candidates: Sequence[float],
    lower_is_closer: bool,
) -> tuple[float, RefusalMetrics]:
    """Choose the threshold minimizing total errors on dev only.

    Ties are broken by picking the middle threshold of the optimal plateau so
    the boundary does not sit flush against a single dev example.
    """
    scored = [
        (cand, evaluate_refusal(dev_questions, scores, cand, lower_is_closer))
        for cand in candidates
    ]
    min_errors = min(m.total_errors for _, m in scored)
    best = [(c, m) for c, m in scored if m.total_errors == min_errors]
    return best[len(best) // 2]


def _format_pct(hits: int, total: int) -> str:
    pct = (100.0 * hits / total) if total else 0.0
    return f"{hits}/{total} ({pct:.1f}%)"


def build_report(
    questions: Sequence[Question],
    kb_chunk_count: int,
    dense_rankings: dict[str, list[RetrievedChunk]],
    bm25_rankings: dict[str, list[RetrievedChunk]],
    hybrid_rankings: dict[str, list[RetrievedChunk]],
    dense_threshold: float,
    bm25_threshold: float,
    rrf_k: int,
) -> str:
    dev_qs = [q for q in questions if q.split == "dev"]
    test_qs = [q for q in questions if q.split == "test"]
    ans_all = sum(1 for q in questions if q.answerable)
    unans_all = len(questions) - ans_all
    ans_dev = sum(1 for q in dev_qs if q.answerable)
    unans_dev = len(dev_qs) - ans_dev
    ans_test = sum(1 for q in test_qs if q.answerable)
    unans_test = len(test_qs) - ans_test

    dense_scores = {qid: r[0].score for qid, r in dense_rankings.items()}
    bm25_scores = {qid: r[0].score for qid, r in bm25_rankings.items()}

    methods = [
        ("Dense (MiniLM + Chroma)", dense_rankings),
        ("BM25 (rank-bm25)", bm25_rankings),
        (f"Hybrid (RRF, k={rrf_k})", hybrid_rankings),
    ]

    lines = [
        "# Evaluation Results",
        "",
        f"- Knowledge base: `{kb_chunk_count}` sections (`tennis_details.md`)",
        f"- Total questions: `{len(questions)}` ({ans_all} answerable, {unans_all} unanswerable)",
        f"- Dev split: `{len(dev_qs)}` ({ans_dev} answerable, {unans_dev} unanswerable)",
        f"- Test split: `{len(test_qs)}` ({ans_test} answerable, {unans_test} unanswerable)",
        f"- Refusal thresholds tuned on **dev only** (minimizing total errors, ties broken at plateau midpoint): dense `<= {dense_threshold:.2f}` (L2 distance), BM25 `>= {bm25_threshold:.2f}`.",
        "",
        "## Retrieval accuracy (answerable questions, before refusal)",
        "",
        "| Method | Dev hit@1 | Dev hit@3 | Test hit@1 | Test hit@3 | All hit@1 | All hit@3 |",
        "|--------|-----------|-----------|------------|------------|-----------|-----------|",
    ]

    for label, rankings in methods:
        d = compute_hits(dev_qs, rankings)
        t = compute_hits(test_qs, rankings)
        a = compute_hits(questions, rankings)
        lines.append(
            f"| {label} "
            f"| {_format_pct(d.hit1, d.total)} | {_format_pct(d.hit3, d.total)} "
            f"| {_format_pct(t.hit1, t.total)} | {_format_pct(t.hit3, t.total)} "
            f"| {_format_pct(a.hit1, a.total)} | {_format_pct(a.hit3, a.total)} |"
        )

    dense_dev_ref = evaluate_refusal(dev_qs, dense_scores, dense_threshold, True)
    dense_test_ref = evaluate_refusal(test_qs, dense_scores, dense_threshold, True)
    bm25_dev_ref = evaluate_refusal(dev_qs, bm25_scores, bm25_threshold, False)
    bm25_test_ref = evaluate_refusal(test_qs, bm25_scores, bm25_threshold, False)

    lines.extend(
        [
            "",
            "## Refusal evaluation (frozen dev threshold applied to test)",
            "",
            "| Method | Rule (tuned on dev) | Dev wrong refusals | Dev wrong answers | Test wrong refusals | Test wrong answers | Test total errors |",
            "|--------|---------------------|--------------------|-------------------|---------------------|--------------------|-------------------|",
            (
                f"| Dense (MiniLM + Chroma) | score <= {dense_threshold:.2f} "
                f"| {dense_dev_ref.false_refusals}/{dense_dev_ref.answerable_total} "
                f"| {dense_dev_ref.false_answers}/{dense_dev_ref.unanswerable_total} "
                f"| {dense_test_ref.false_refusals}/{dense_test_ref.answerable_total} "
                f"| {dense_test_ref.false_answers}/{dense_test_ref.unanswerable_total} "
                f"| {dense_test_ref.total_errors}/{len(test_qs)} |"
            ),
            (
                f"| BM25 (rank-bm25) | score >= {bm25_threshold:.2f} "
                f"| {bm25_dev_ref.false_refusals}/{bm25_dev_ref.answerable_total} "
                f"| {bm25_dev_ref.false_answers}/{bm25_dev_ref.unanswerable_total} "
                f"| {bm25_test_ref.false_refusals}/{bm25_test_ref.answerable_total} "
                f"| {bm25_test_ref.false_answers}/{bm25_test_ref.unanswerable_total} "
                f"| {bm25_test_ref.total_errors}/{len(test_qs)} |"
            ),
            (
                f"| Hybrid (RRF, k={rrf_k}) | dense gate <= {dense_threshold:.2f} "
                f"| {dense_dev_ref.false_refusals}/{dense_dev_ref.answerable_total} "
                f"| {dense_dev_ref.false_answers}/{dense_dev_ref.unanswerable_total} "
                f"| {dense_test_ref.false_refusals}/{dense_test_ref.answerable_total} "
                f"| {dense_test_ref.false_answers}/{dense_test_ref.unanswerable_total} "
                f"| {dense_test_ref.total_errors}/{len(test_qs)} |"
            ),
            "",
            "Note on Hybrid refusal: RRF scores depend only on rank order, not on absolute relevance, so a raw RRF threshold cannot separate in-domain from out-of-domain questions. In the table above, Hybrid reuses the dev-tuned dense distance gate to decide whether to refuse and uses RRF to rank chunks when accepted.",
            "",
            "## Test-set failure details",
            "",
        ]
    )

    for label, rankings in methods:
        misses = [
            q for q in test_qs
            if q.answerable and rankings[q.id][0].chunk.title != q.expected_section
        ]
        lines.append(f"### {label} — test hit@1 misses ({len(misses)})")
        if not misses:
            lines.append("- None")
        else:
            for q in misses:
                got = rankings[q.id][0].chunk.title
                lines.append(
                    f"- `{q.id}`: \"{q.question}\" — expected **{q.expected_section}**, got **{got}**"
                )
        lines.append("")

    for label, scores, thr, lower in [
        ("Dense", dense_scores, dense_threshold, True),
        ("BM25", bm25_scores, bm25_threshold, False),
    ]:
        bad_ref = []
        bad_ans = []
        for q in test_qs:
            refused = scores[q.id] > thr if lower else scores[q.id] < thr
            if q.answerable and refused:
                bad_ref.append(f"- `{q.id}` (score={scores[q.id]:.3f}): \"{q.question}\"")
            elif not q.answerable and not refused:
                bad_ans.append(f"- `{q.id}` (score={scores[q.id]:.3f}): \"{q.question}\"")
        lines.append(f"### {label} — test refusal errors")
        lines.append(f"- Wrongly refused ({len(bad_ref)}):")
        lines.extend(f"  {item}" for item in bad_ref) if bad_ref else lines.append("  - None")
        lines.append(f"- Wrongly answered ({len(bad_ans)}):")
        lines.extend(f"  {item}" for item in bad_ans) if bad_ans else lines.append("  - None")
        lines.append("")

    lines.append(
        "> Honest note: this question set is small and hand-written for this repo, "
        "so differences of one or two questions are within noise and should not be "
        "read as a general benchmark result."
    )
    return "\n".join(lines) + "\n"


def run_eval(
    kb_path: Path,
    questions_path: Path,
    output_path: Path,
    offline: bool = False,
    rrf_k: int = 60,
) -> str:
    chunks = load_chunks(kb_path)
    questions = load_questions(questions_path)

    valid_titles = {chunk.title for chunk in chunks}
    for q in questions:
        if q.answerable and q.expected_section not in valid_titles:
            raise ValueError(
                f"Question {q.id} expects unknown section: {q.expected_section!r}"
            )

    embedder = MiniLMEmbedder(local_files_only=offline)
    dense_retriever = Retriever(chunks, embedder=embedder)
    bm25_retriever = BM25Retriever(chunks)

    n_chunks = len(chunks)
    dense_rankings: dict[str, list[RetrievedChunk]] = {}
    bm25_rankings: dict[str, list[RetrievedChunk]] = {}
    hybrid_rankings: dict[str, list[RetrievedChunk]] = {}

    for q in questions:
        d_res = dense_retriever.retrieve(q.question, k=n_chunks)
        b_res = bm25_retriever.retrieve(q.question, k=n_chunks)
        h_res = reciprocal_rank_fusion([d_res, b_res], rrf_k=rrf_k)
        dense_rankings[q.id] = d_res
        bm25_rankings[q.id] = b_res
        hybrid_rankings[q.id] = h_res

    dev_qs = [q for q in questions if q.split == "dev"]
    dense_scores = {qid: r[0].score for qid, r in dense_rankings.items()}
    bm25_scores = {qid: r[0].score for qid, r in bm25_rankings.items()}

    dense_candidates = [round(i * 0.02, 2) for i in range(126)]  # 0.00 .. 2.50
    max_bm25 = max(bm25_scores[q.id] for q in dev_qs)
    bm25_steps = int((max_bm25 + 0.5) / 0.1) + 1
    bm25_candidates = [round(i * 0.1, 2) for i in range(bm25_steps)]

    dense_threshold, _ = tune_threshold(dev_qs, dense_scores, dense_candidates, True)
    bm25_threshold, _ = tune_threshold(dev_qs, bm25_scores, bm25_candidates, False)

    report = build_report(
        questions=questions,
        kb_chunk_count=len(chunks),
        dense_rankings=dense_rankings,
        bm25_rankings=bm25_rankings,
        hybrid_rankings=hybrid_rankings,
        dense_threshold=dense_threshold,
        bm25_threshold=bm25_threshold,
        rrf_k=rrf_k,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TennisRAG retrieval evaluation.")
    parser.add_argument("--kb", type=Path, default=REPO_ROOT / "tennis_details.md")
    parser.add_argument("--questions", type=Path, default=REPO_ROOT / "eval" / "questions.json")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "eval" / "results.md")
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Load all-MiniLM-L6-v2 strictly from the local Hugging Face cache.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_eval(
        kb_path=args.kb,
        questions_path=args.questions,
        output_path=args.output,
        offline=args.offline,
        rrf_k=args.rrf_k,
    )
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
