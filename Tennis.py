"""Command-line entry point for TennisRAG.

Usage:
    python Tennis.py                        # run the three default sample questions
    python Tennis.py --question "What is tennis?"
    python Tennis.py --interactive          # ask questions in a loop
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tennisrag import (
    ExtractiveGenerator,
    LlamaGenerator,
    Retriever,
    TennisRAG,
    load_chunks,
)

DEFAULT_KB_PATH = "tennis_details.md"
SAMPLE_QUESTIONS = [
    "What is tennis?",
    "How does scoring work in a tennis game?",
    "Who won the football World Cup in 2018?",
]


def build_rag(
    kb_path: str | Path,
    k: int,
    threshold: float,
    mode: str = "extractive",
) -> TennisRAG:
    chunks = load_chunks(kb_path)
    print(f"Loaded {len(chunks)} chunks from {kb_path}")
    retriever = Retriever(chunks)
    generator = ExtractiveGenerator() if mode == "extractive" else LlamaGenerator()
    return TennisRAG(retriever=retriever, generator=generator, k=k, threshold=threshold)


def display_response(question: str, rag: TennisRAG) -> None:
    print(f"\nQ: {question}")
    response = rag.answer(question)
    if response.refused:
        print(f"A: {response.answer} (refused: no chunk within threshold)")
        return

    print(f"A: {response.answer}")
    sources = ", ".join(
        f"{item.chunk.title} (score: {item.score:.3f})" for item in response.sources
    )
    print(f"Sources: {sources}")


def run_interactive(rag: TennisRAG) -> None:
    print("Interactive mode. Type 'quit' or 'exit' to stop.")
    while True:
        try:
            question = input("\nQuestion> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"quit", "exit"}:
            break
        display_response(question, rag)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask tennis questions using TennisRAG.")
    parser.add_argument(
        "--kb",
        default=DEFAULT_KB_PATH,
        help=f"Path to Markdown knowledge base (default: {DEFAULT_KB_PATH})",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=2,
        help="Maximum number of chunks to retrieve (default: 2)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=1.12,
        help="Maximum distance score to accept a chunk (lower is closer, default: 1.12)",
    )
    parser.add_argument(
        "--mode",
        choices=("extractive", "llama"),
        default="extractive",
        help="Answer mode: extractive quotes relevant sentences with no LLM (default); llama uses Llama-3.2-1B-Instruct.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "-q",
        "--question",
        help="Ask a single question and exit.",
    )
    mode.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="Start an interactive question-answering loop.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not Path(args.kb).exists():
        raise SystemExit(f"Please put the knowledge base file here first: {args.kb}")

    rag = build_rag(kb_path=args.kb, k=args.k, threshold=args.threshold, mode=args.mode)

    if args.question:
        display_response(args.question, rag)
    elif args.interactive:
        run_interactive(rag)
    else:
        for question in SAMPLE_QUESTIONS:
            display_response(question, rag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
