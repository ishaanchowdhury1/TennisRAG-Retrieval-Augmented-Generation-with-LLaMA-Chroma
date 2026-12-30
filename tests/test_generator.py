"""Tests for LlamaGenerator lazy loading and prompt construction."""

from __future__ import annotations

import sys

from tennisrag.generator import LlamaGenerator, SYSTEM_PROMPT, build_messages
from tennisrag.kb import Chunk
from tennisrag.retriever import RetrievedChunk


def test_llama_generator_loads_lazily(monkeypatch) -> None:
    """Instantiating LlamaGenerator must not import transformers or load a model."""
    monkeypatch.delitem(sys.modules, "transformers", raising=False)
    gen = LlamaGenerator()

    assert gen._pipe is None
    assert "transformers" not in sys.modules


def test_build_messages_includes_section_title_and_question() -> None:
    chunks = [
        RetrievedChunk(
            chunk=Chunk(title="Serving rules", content="The server gets two attempts."),
            score=0.42,
        )
    ]
    messages = build_messages("How many serves do you get?", chunks)

    assert len(messages) == 2
    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert "[Serving rules]" in messages[1]["content"]
    assert "The server gets two attempts." in messages[1]["content"]
    assert "Question: How many serves do you get?" in messages[1]["content"]
