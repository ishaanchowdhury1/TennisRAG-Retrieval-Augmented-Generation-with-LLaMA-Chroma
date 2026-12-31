# TennisRAG

[![Tests](https://github.com/ishaanchowdhury1/TennisRAG-Retrieval-Augmented-Generation-with-LLaMA-Chroma/actions/workflows/tests.yml/badge.svg)](https://github.com/ishaanchowdhury1/TennisRAG-Retrieval-Augmented-Generation-with-LLaMA-Chroma/actions/workflows/tests.yml)

A small, tested Retrieval-Augmented Generation (RAG) project over a 20-section Markdown tennis knowledge base (`tennis_details.md`). It retrieves matching sections with `all-MiniLM-L6-v2` and ChromaDB, refuses with `"I don't know"` when nothing is close enough, and runs out of the box in **extractive mode** with no gated model or API token required. Llama 3.2 1B Instruct is available as an optional mode when `HF_TOKEN` is set.

## Architecture

```text
tennis_details.md (20 ## sections)
        │
        ▼
  tennisrag/kb.py          split by "##", keeping section titles
        │
        ▼
  tennisrag/retriever.py   MiniLM embeddings (lazy) + ChromaDB (L2 distance)
        │
   User question ──► top-k chunks filtered by distance threshold (default <= 1.12)
        │
        ├── nothing within threshold ──► refused=True ("I don't know")
        │
        └── matching chunks ──► tennisrag/generator.py
                                  ├── ExtractiveGenerator (default, no model)
                                  └── LlamaGenerator (optional, lazy, needs HF_TOKEN)
                                        │
                                        ▼
                            answer + source sections + scores
```

Retrieved chunk text is placed inside `<context>...</context>` delimiters with literal context tags escaped in `format_context()`, and the Llama system prompt instructs the model to treat context strictly as untrusted data.

## Quick start (no token needed)

Requires Python 3.10+.

```bash
git clone https://github.com/ishaanchowdhury1/TennisRAG-Retrieval-Augmented-Generation-with-LLaMA-Chroma.git
cd TennisRAG-Retrieval-Augmented-Generation-with-LLaMA-Chroma
pip install -r requirements.txt
```

### Streamlit web demo (extractive mode by default)

```bash
streamlit run app.py
```

The app opens in **Extractive (no model needed)** mode, shows the quoted answer with section citations, lists retrieved source sections and distance scores, and displays `"I don't know"` when a question is refused. Example buttons include an out-of-domain football question.

### Command line

```bash
# Default extractive mode (runs 3 sample questions)
python Tennis.py

# Ask a single question
python Tennis.py --question "How does a tiebreak work at 6-6?"

# Interactive loop
python Tennis.py --interactive
```

### Optional: Llama 3.2 1B mode

Llama 3.2 1B Instruct is a gated model. To enable it:

1. Accept the license at https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct.
2. Export your token in the environment (never put tokens in code):
   ```bash
   export HF_TOKEN="your_token_here"
   ```
3. Switch the sidebar radio in `app.py` to **Llama 3.2 1B**, or run `python Tennis.py --mode llama`.

If `HF_TOKEN` is missing in the Streamlit app, it shows a clear warning instead of crashing.

## Evaluation

Evaluated with `eval/run_eval.py` on `eval/questions.json` against the 20-section `tennis_details.md`: **44 labelled questions** (33 answerable with paraphrases, synonyms, and a few typos; 11 unanswerable), split 50/50 into a **dev set** (22: 16 answerable, 6 unanswerable) and a held-out **test set** (22: 17 answerable, 5 unanswerable). Refusal thresholds were tuned on the **dev set only** and frozen before evaluating on the test set.

```bash
python eval/run_eval.py          # add --offline to use only a cached MiniLM model
```

Full per-question error details are saved in [`eval/results.md`](eval/results.md).

### Retrieval accuracy (answerable questions, before refusal)

| Method | Dev hit@1 | Dev hit@3 | Test hit@1 | Test hit@3 | All hit@1 | All hit@3 |
|--------|-----------|-----------|------------|------------|-----------|-----------|
| Dense (MiniLM + Chroma) | 13/16 (81.2%) | 15/16 (93.8%) | 13/17 (76.5%) | 16/17 (94.1%) | 26/33 (78.8%) | 31/33 (93.9%) |
| BM25 (rank-bm25) | 12/16 (75.0%) | 14/16 (87.5%) | 12/17 (70.6%) | 15/17 (88.2%) | 24/33 (72.7%) | 29/33 (87.9%) |
| Hybrid (RRF, k=60) | 11/16 (68.8%) | 15/16 (93.8%) | 14/17 (82.4%) | 17/17 (100.0%) | 25/33 (75.8%) | 32/33 (97.0%) |

### Refusal evaluation (frozen dev threshold applied to test)

| Method | Rule (tuned on dev) | Dev wrong refusals | Dev wrong answers | Test wrong refusals | Test wrong answers | Test total errors |
|--------|---------------------|--------------------|-------------------|---------------------|--------------------|-------------------|
| Dense (MiniLM + Chroma) | score <= 1.12 | 2/16 | 0/6 | 4/17 | 2/5 | 6/22 |
| BM25 (rank-bm25) | score >= 3.40 | 1/16 | 0/6 | 5/17 | 1/5 | 6/22 |
| Hybrid (RRF, k=60) | dense gate <= 1.12 | 2/16 | 0/6 | 4/17 | 2/5 | 6/22 |

**Honest notes on the results:**
- **Overall, Dense still leads hit@1 by one question** (26/33 vs 25/33 for Hybrid and 24/33 for BM25). Hybrid is ahead on test hit@1 (14/17 vs 13/17), test hit@3 (17/17 vs 16/17), and overall hit@3 (32/33 vs 31/33), while BM25 trails Dense on both hit@1 and hit@3.
- **Stopword and bare-year filtering fixed most BM25 false answers, with a trade-off.** After filtering English stopwords and bare 4-digit years (while keeping tennis terms like `"match"` and `"shot"`), BM25 wrong answers on unanswerable test questions fell from 4/5 to 1/5 (only the basketball `"three-point shot"` question still passed). However, BM25 wrong refusals rose from 0/17 to 5/17, leaving all three methods tied at 6/22 total test refusal errors.
- Dense wrongly refused 4/17 test questions (including typos like `"sllice"` and `"Wimbeldon"`) and let 2/5 unanswerable questions through (basketball three-point shot and Wimbledon prize money).
- Because RRF scores depend only on rank order rather than absolute relevance, Hybrid reuses the dev-tuned dense distance gate for refusal.
- **Small dataset:** the 44 questions were written by me for this repo, so differences of one or two questions are noise.

## Running tests

Tests are fully offline and fast (no model downloads or `HF_TOKEN` needed):

```bash
pip install -r requirements-dev.txt
pytest -v
```

CI runs `pytest -v` on Python 3.11 and 3.12 via [`.github/workflows/tests.yml`](.github/workflows/tests.yml).

## Project structure

```text
├── tennisrag/
│   ├── kb.py             # Markdown ## chunker
│   ├── retriever.py      # ChromaDB retriever with pluggable lazy embedder
│   ├── generator.py      # ExtractiveGenerator, LlamaGenerator (lazy), prompt escaping
│   └── rag.py            # TennisRAG pipeline and RAGResponse dataclass
├── app.py                # Streamlit demo (extractive default + optional Llama mode)
├── Tennis.py             # CLI entry point (--question, --interactive, --mode)
├── tennis_details.md     # 20-section factual tennis knowledge base
├── eval/
│   ├── questions.json    # 44 labelled questions (dev/test split)
│   ├── run_eval.py       # Dense vs BM25 vs RRF evaluation script
│   └── results.md        # Saved evaluation output and error analysis
├── tests/                # Offline pytest suite + Streamlit AppTest
├── requirements.txt
└── requirements-dev.txt
```

## Limitations

- **Small knowledge base:** answers come from one 20-section Markdown file (`tennis_details.md`), so valid tennis topics outside those sections are refused or missed.
- **1B model reliability:** even with grounded context, a 1-billion-parameter model can still paraphrase inaccurately or miss details; always check the cited source sections.
- **Extractive mode only quotes:** it returns matching sentences verbatim with section citations rather than synthesizing a new explanation.
- **No streaming or multi-turn memory:** each question is answered independently in a single call.
- **Single-file, in-memory index:** ChromaDB runs in memory on startup and is not built for large multi-document corpora.

## Author

Ishaan Chowdhury · [@ishaanchowdhury1](https://github.com/ishaanchowdhury1)
