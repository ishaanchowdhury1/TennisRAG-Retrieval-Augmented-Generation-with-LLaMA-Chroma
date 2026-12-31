"""Streamlit demo for TennisRAG.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from tennisrag import (
    ExtractiveGenerator,
    LlamaGenerator,
    Retriever,
    TennisRAG,
    load_chunks,
)

KB_PATH = Path(__file__).resolve().parent / "tennis_details.md"
MODE_EXTRACTIVE = "Extractive (no model needed)"
MODE_LLAMA = "Llama 3.2 1B"

EXAMPLE_QUESTIONS = [
    "How does scoring work in a tennis game?",
    "How tall is the net in the middle?",
    "When did the Australian Open and US Open adopt live electronic line calling?",
    "Who won the FIFA football World Cup in 2018?",
]


@st.cache_resource(show_spinner="Indexing tennis knowledge base...")
def get_default_retriever() -> Retriever:
    chunks = load_chunks(KB_PATH)
    return Retriever(chunks)


def get_retriever() -> Retriever:
    # Allows offline automated tests (AppTest) to inject a fake retriever.
    custom = st.session_state.get("_test_retriever")
    if custom is not None:
        return custom
    return get_default_retriever()


@st.cache_resource(show_spinner="Loading Llama 3.2 1B...")
def get_llama_generator() -> LlamaGenerator:
    return LlamaGenerator()


def main() -> None:
    st.set_page_config(page_title="TennisRAG", page_icon="🎾", layout="centered")
    st.title("TennisRAG")
    st.caption(
        "Ask questions about tennis grounded in a 20-section Markdown knowledge base. "
        "Runs out of the box in extractive mode with no LLM token required."
    )

    with st.sidebar:
        st.header("Settings")
        mode = st.radio(
            "Answer mode",
            options=[MODE_EXTRACTIVE, MODE_LLAMA],
            index=0,
            key="answer_mode",
        )
        k = st.slider("Retrieved chunks (k)", min_value=1, max_value=5, value=2)
        threshold = st.slider(
            "Refusal distance threshold",
            min_value=0.4,
            max_value=1.8,
            value=1.12,
            step=0.02,
            help=(
                "Lower L2 distance means a closer match. "
                "Default 1.12 was tuned on the dev split in eval/results.md."
            ),
        )
        st.caption(
            "Llama 3.2 1B is a gated model. To use it, accept its license on Hugging Face "
            "and set the HF_TOKEN environment variable before launching Streamlit."
        )

    st.subheader("Try an example")
    cols = st.columns(2)
    for idx, example in enumerate(EXAMPLE_QUESTIONS):
        if cols[idx % 2].button(example, key=f"example_{idx}", use_container_width=True):
            st.session_state["question_input"] = example
            st.session_state["submitted_question"] = example

    with st.form("ask_form"):
        question = st.text_input(
            "Ask a question",
            key="question_input",
            placeholder="e.g. How does a tiebreak work at 6-6?",
        )
        submitted = st.form_submit_button("Ask")
        if submitted and question.strip():
            st.session_state["submitted_question"] = question.strip()

    active_question = st.session_state.get("submitted_question", "").strip()
    if not active_question:
        return

    llama_ready = bool(os.getenv("HF_TOKEN"))
    if mode == MODE_LLAMA and not llama_ready:
        st.warning(
            "Llama 3.2 1B is unavailable because `HF_TOKEN` is not set. "
            "Accept the license at https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct, "
            "export `HF_TOKEN` in your environment, and restart the app — or switch back "
            "to **Extractive (no model needed)**."
        )
        return

    retriever = get_retriever()
    generator = ExtractiveGenerator() if mode == MODE_EXTRACTIVE else get_llama_generator()
    rag = TennisRAG(retriever=retriever, generator=generator, k=k, threshold=threshold)

    try:
        response = rag.answer(active_question)
    except Exception as exc:
        if mode == MODE_LLAMA:
            st.error(
                f"Could not generate an answer with Llama 3.2 1B ({exc}). "
                "Verify that your HF_TOKEN has access to the gated model and the weights "
                "can be downloaded, or switch to Extractive (no model needed)."
            )
            return
        raise

    st.divider()
    st.markdown(f"**Question:** {active_question}")

    if response.refused:
        st.info("I don't know — nothing in the knowledge base was close enough to answer this question.")
        st.caption(f"No chunks met the distance threshold (<= {threshold:.2f}).")
        return

    st.subheader("Answer")
    st.write(response.answer)

    st.subheader("Sources")
    for item in response.sources:
        with st.expander(f"{item.chunk.title} (distance: {item.score:.3f})"):
            st.write(item.chunk.content)


if __name__ == "__main__":
    main()
