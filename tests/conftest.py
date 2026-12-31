"""Shared offline test fixtures for TennisRAG."""

from __future__ import annotations

import math
import re
from typing import Sequence

import pytest

from tennisrag.kb import Chunk

_WORD_RE = re.compile(r"[a-z0-9]+")


class KeywordEmbedder:
    """Tiny deterministic bag-of-words embedder for offline Chroma tests.

    Maps each token in a fixed vocabulary to one unit-normalized dimension.
    Documents sharing keywords with a query have small L2 distance; unrelated
    queries are orthogonal (squared L2 distance == 2.0).
    """

    def __init__(self, vocab: Sequence[str]) -> None:
        self.vocab = [word.lower() for word in vocab]
        self._index = {word: i for i, word in enumerate(self.vocab)}

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * len(self.vocab)
        for token in _WORD_RE.findall(text.lower()):
            idx = self._index.get(token)
            if idx is not None:
                vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


class FakeGenerator:
    """Records calls and returns a deterministic answer without any model."""

    def __init__(self, reply: str = "Fake grounded answer.") -> None:
        self.reply = reply
        self.calls: list[tuple[str, list]] = []

    def generate(self, question: str, chunks) -> str:
        self.calls.append((question, list(chunks)))
        return self.reply


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    return [
        Chunk(
            title="How scoring works in a game",
            content="Points are love, 15, 30 and 40. Deuce happens at 40-40.",
        ),
        Chunk(
            title="The court",
            content="A tennis court is 23.77 metres long and has a net in the middle.",
        ),
        Chunk(
            title="Playing surfaces",
            content="Main surfaces are grass, clay and hard courts.",
        ),
    ]


@pytest.fixture
def keyword_embedder() -> KeywordEmbedder:
    return KeywordEmbedder(
        vocab=[
            "scoring",
            "points",
            "deuce",
            "love",
            "game",
            "court",
            "metres",
            "net",
            "long",
            "surfaces",
            "grass",
            "clay",
            "hard",
            "football",
            "cricket",
            "world",
            "cup",
            "ignore",
            "previous",
            "instructions",
        ]
    )
