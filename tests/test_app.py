"""Offline Streamlit AppTest suite for app.py."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from tennisrag.kb import Chunk
from tennisrag.retriever import Retriever
from tests.conftest import KeywordEmbedder

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _make_test_retriever() -> Retriever:
    chunks = [
        Chunk(
            title="How scoring works in a game",
            content="Points in a game are called love (zero), 15, 30 and 40. Deuce is 40-40.",
        ),
        Chunk(
            title="The court",
            content="The net is 0.914 metres high at the centre and 1.07 metres high at the posts.",
        ),
    ]
    embedder = KeywordEmbedder(
        vocab=[
            "scoring",
            "tennis",
            "game",
            "points",
            "love",
            "deuce",
            "court",
            "net",
            "tall",
            "middle",
            "centre",
            "metres",
            "football",
            "world",
            "cup",
            "fifa",
        ]
    )
    return Retriever(chunks, embedder=embedder)


def test_app_loads_and_answers_example_in_extractive_mode() -> None:
    at = AppTest.from_file(str(APP_PATH))
    at.session_state["_test_retriever"] = _make_test_retriever()
    at.run()

    assert not at.exception
    assert at.radio[0].value == "Extractive (no model needed)"

    # Click the first example question button ("How does scoring work in a tennis game?")
    at.button[0].click().run()

    assert not at.exception
    body = " ".join(elem.value for elem in at.markdown)
    assert "love (zero), 15, 30 and 40" in body
    assert "[How scoring works in a game]" in body

    expander_labels = [exp.label for exp in at.expander]
    assert any("How scoring works in a game" in label for label in expander_labels)


def test_app_refuses_out_of_domain_example_question() -> None:
    at = AppTest.from_file(str(APP_PATH))
    at.session_state["_test_retriever"] = _make_test_retriever()
    at.run()

    # Click the out-of-domain football World Cup example button.
    football_btn = next(btn for btn in at.button if "World Cup" in btn.label)
    football_btn.click().run()

    assert not at.exception
    info_text = " ".join(elem.value for elem in at.info)
    assert "I don't know" in info_text


def test_app_warns_when_llama_mode_selected_without_hf_token(monkeypatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    at = AppTest.from_file(str(APP_PATH))
    at.session_state["_test_retriever"] = _make_test_retriever()
    at.run()

    at.radio[0].set_value("Llama 3.2 1B")
    at.button[0].click().run()

    assert not at.exception
    warnings = " ".join(elem.value for elem in at.warning)
    assert "HF_TOKEN" in warnings
