# TennisRAG: Retrieval-Augmented Generation with LLaMA & Chroma

A from-scratch RAG pipeline that answers natural language questions about tennis using semantic search over a custom knowledge base, powered by LLaMA 3.2 and ChromaDB.

---

## How It Works

```
tennis_details.md
      |
      v
Markdown Splitter  →  Text Chunks
      |
      v
HuggingFace Embeddings (all-MiniLM-L6-v2)
      |
      v
ChromaDB Vector Store
      |
      v
User Query  →  Similarity Search  →  Retrieved Context
                                            |
                                            v
                                    LLaMA 3.2 (1B)  →  Answer
```

---

## Features

- Markdown-aware document chunking via `MarkdownHeaderTextSplitter`
- Semantic embeddings using `all-MiniLM-L6-v2` (sentence-transformers)
- Vector storage and retrieval with ChromaDB
- Threshold-based fallback — returns "I don't know" when similarity score is too low
- Text generation with `meta-llama/Llama-3.2-1B` via HuggingFace Transformers

---

## Setup

### 1. Install dependencies
```bash
pip install langchain_community langchain_text_splitters chromadb sentence-transformers transformers huggingface_hub
```

### 2. Add your tennis knowledge base
Place your `tennis_details.md` file in the project root. The file should use `##` headers for each topic section.

### 3. Authenticate with HuggingFace
```python
from huggingface_hub import login
login()  # Enter your HF token when prompted
```
> LLaMA 3.2 is a gated model — you need to request access at huggingface.co/meta-llama

### 4. Run
```bash
python Tennis.py
```

---

## Example

```
Q: What is tennis?
A: Tennis is a racket sport played between two players (singles) or two teams of two (doubles)...

Q: What is a gated model?
A: I don't know the answer
```

---

## Tech Stack

| Library | Purpose |
|---------|---------|
| `langchain_community` | Document loading |
| `langchain_text_splitters` | Markdown chunking |
| `sentence-transformers` | Text embeddings |
| `chromadb` | Vector database |
| `transformers` | LLaMA text generation |
| `huggingface_hub` | Model authentication |

---

## Project Structure

```
├── Tennis.py           # Full RAG pipeline
├── tennis_details.md   # Knowledge base (add your own)
└── README.md
```

---

## Author

Ishaan Chowdhury · [@Ishaan20072612](https://github.com/Ishaan20072612)
