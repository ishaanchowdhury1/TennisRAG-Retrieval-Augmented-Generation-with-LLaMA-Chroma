"""High-level RAG pipeline combining retrieval, threshold refusal, and generation."""

from __future__ import annotations

from dataclasses import dataclass

from tennisrag.generator import Generator
from tennisrag.retriever import RetrievedChunk, Retriever

REFUSAL_MESSAGE = "I don't know the answer"


@dataclass(frozen=True)
class RAGResponse:
    """Structured output returned by ``TennisRAG.answer()``."""

    answer: str
    sources: list[RetrievedChunk]
    refused: bool


class TennisRAG:
    """Retrieve relevant chunks and generate a grounded answer, or refuse."""

    def __init__(
        self,
        retriever: Retriever,
        generator: Generator,
        k: int = 2,
        threshold: float = 1.0,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.k = k
        self.threshold = threshold

    def answer(self, question: str) -> RAGResponse:
        """Answer a question using retrieved chunks, refusing if none are close."""
        results = self.retriever.retrieve(
            question,
            k=self.k,
            threshold=self.threshold,
        )
        if not results:
            return RAGResponse(answer=REFUSAL_MESSAGE, sources=[], refused=True)

        text = self.generator.generate(question, results)
        return RAGResponse(answer=text, sources=results, refused=False)
