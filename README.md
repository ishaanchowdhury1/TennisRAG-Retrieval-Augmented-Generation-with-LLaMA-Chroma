# TennisRAG: Retrieval-Augmented Generation with Llama and ChromaDB

A small RAG pipeline that answers tennis questions from a Markdown knowledge base. It finds the most relevant sections with semantic search, then lets Llama 3.2 answer using only those sections. If nothing in the knowledge base is close enough, it says "I don't know".

## How it works

```
tennis_details.md
      │
      ▼
Markdown splitter (one chunk per ## section)
      │
      ▼
MiniLM embeddings (all-MiniLM-L6-v2)
      │
      ▼
ChromaDB vector store (in memory)
      │
User question ─► similarity search ─► best 2 chunks
                                           │
                                           ▼
                              Llama 3.2 1B Instruct ─► answer
```

## Features

- **Markdown-aware chunking:** one chunk per `##` section, with the section title kept in the text
- **Semantic search:** `all-MiniLM-L6-v2` embeddings and ChromaDB
- **"I don't know" guard:** if the best match is too far away (score above the threshold), the model is not asked at all
- **Grounded answers:** Llama is told to answer only from the retrieved text
- **Runs out of the box:** a sample knowledge base `tennis_details.md` is included. You can replace it with your own, as long as it uses `##` headers.

## Run it

You need Python 3.10 or newer.

1. Clone and install:

```bash
git clone https://github.com/ishaanchowdhury1/TennisRAG-Retrieval-Augmented-Generation-with-LLaMA-Chroma.git
cd TennisRAG-Retrieval-Augmented-Generation-with-LLaMA-Chroma
pip install -r requirements.txt
```

2. Llama 3.2 is a gated model. Accept its license at https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct, then set your Hugging Face token as an environment variable named `HF_TOKEN`.

3. Run:

```bash
python Tennis.py
```

The script asks three test questions: two about tennis, and one that is not in the knowledge base (it should answer "I don't know the answer").

## Settings you can change

In `Tennis.py`, the function `retrieve_and_generate(query, k=2, threshold=1.0)`:

- `k`: how many chunks to retrieve
- `threshold`: how close a chunk must be to count. Lower score means a closer match. If you get "I don't know" too often, try `1.2`.

## Project structure

```
├── Tennis.py           # the full RAG pipeline
├── tennis_details.md   # sample knowledge base (replace with your own)
├── requirements.txt    # Python dependencies
└── README.md
```

## Tech stack

| Library | Purpose |
|---------|---------|
| langchain-community | Document loading and the Chroma connection |
| langchain-text-splitters | Markdown header splitting |
| langchain-huggingface, sentence-transformers | MiniLM embeddings |
| chromadb | Vector database |
| transformers | Llama 3.2 text generation |

## Evaluation

We evaluated three retrievers on `eval/questions.json` against the 20-section `tennis_details.md`: **44 labelled questions** (33 answerable, 11 unanswerable), split 50/50 into a **dev set** (22: 16 answerable, 6 unanswerable) and a held-out **test set** (22: 17 answerable, 5 unanswerable). Answerable questions use paraphrased wording, synonyms, and a few typos. Refusal thresholds were tuned on the **dev set only** and frozen before evaluating on the test set.

Reproduce it with:

```bash
python eval/run_eval.py          # add --offline to use only a cached MiniLM model
```

Full per-question error details are saved in [`eval/results.md`](eval/results.md).

### Retrieval accuracy (answerable questions, before refusal)

| Method | Dev hit@1 | Dev hit@3 | Test hit@1 | Test hit@3 | All hit@1 | All hit@3 |
|--------|-----------|-----------|------------|------------|-----------|-----------|
| Dense (MiniLM + Chroma) | 11/16 (68.8%) | 15/16 (93.8%) | 13/17 (76.5%) | 16/17 (94.1%) | 24/33 (72.7%) | 31/33 (93.9%) |
| BM25 (rank-bm25) | 12/16 (75.0%) | 14/16 (87.5%) | 11/17 (64.7%) | 16/17 (94.1%) | 23/33 (69.7%) | 30/33 (90.9%) |
| Hybrid (RRF, k=60) | 10/16 (62.5%) | 16/16 (100.0%) | 13/17 (76.5%) | 16/17 (94.1%) | 23/33 (69.7%) | 32/33 (97.0%) |

### Refusal evaluation (frozen dev threshold applied to test)

| Method | Rule (tuned on dev) | Dev wrong refusals | Dev wrong answers | Test wrong refusals | Test wrong answers | Test total errors |
|--------|---------------------|--------------------|-------------------|---------------------|--------------------|-------------------|
| Dense (MiniLM + Chroma) | score <= 1.12 | 2/16 | 0/6 | 4/17 | 2/5 | 6/22 |
| BM25 (rank-bm25) | score >= 5.30 | 0/16 | 2/6 | 0/17 | 4/5 | 4/22 |
| Hybrid (RRF, k=60) | dense gate <= 1.12 | 2/16 | 0/6 | 4/17 | 2/5 | 6/22 |

**Honest takeaways:**
- **Hybrid is not better at hit@1.** It ties dense on test hit@1 (13/17) and trails dense by one question overall (23/33 vs 24/33). It edges ahead by one question on overall hit@3 (32/33 vs 31/33).
- **Refusal is still brittle on both sides:** dense wrongly refused 4/17 test questions (including ones with typos like `"sllice"` and `"Wimbeldon"`) and let 2/5 unanswerable questions through (basketball three-point shot and Wimbledon prize money). BM25 refused 0/17 answerable questions, but let 4/5 unanswerable questions through because common words and numbers (e.g. `2022`, `match`, `shot`) inflate raw BM25 scores without stopword filtering.
- Because RRF scores depend only on rank order, raw RRF scores cannot separate in-domain from out-of-domain queries, so Hybrid reuses the dev-tuned dense distance gate for refusal.
- **Small sample size:** this question set has only 44 questions and was written by me, so differences of one or two questions are noise rather than a conclusive winner.

## Limitations

- It answers from one small Markdown file, and it is a learning project, not a production system.
- A 1B model can still make mistakes, even with good context. Check the printed context if an answer looks wrong.
- The first run downloads the models, which can take a few minutes.

## Author

Ishaan Chowdhury · [@ishaanchowdhury1](https://github.com/ishaanchowdhury1)
