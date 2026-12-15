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

## Limitations

- It answers from one small Markdown file, and it is a learning project, not a production system.
- A 1B model can still make mistakes, even with good context. Check the printed context if an answer looks wrong.
- The first run downloads the models, which can take a few minutes.

## Author

Ishaan Chowdhury · [@ishaanchowdhury1](https://github.com/ishaanchowdhury1)
