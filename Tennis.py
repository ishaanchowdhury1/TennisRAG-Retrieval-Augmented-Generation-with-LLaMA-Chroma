# ============================================================
# TennisRAG: answer tennis questions from a small knowledge base
# ============================================================
# Install first:
#   pip install -r requirements.txt
#
# Llama is a gated model:
#   1. Accept the license on https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct
#   2. Set your token as an environment variable:  HF_TOKEN
#      (never type the token in the code)
#
# The knowledge base file tennis_details.md must be in the same folder.

import os

KB_PATH = "tennis_details.md"

if not os.path.exists(KB_PATH):
    raise SystemExit(f"Please put the knowledge base file here first: {KB_PATH}")

if os.getenv("HF_TOKEN"):
    from huggingface_hub import login
    login(token=os.getenv("HF_TOKEN"))

# ============================================================
# 1. Load the Knowledge Base
# ============================================================

from langchain_community.document_loaders import TextLoader

loader = TextLoader(KB_PATH, encoding="utf-8")
text_doc = loader.load()
print("📄 Loaded characters:", len(text_doc[0].page_content))

# ============================================================
# 2. Split by Markdown Headers (one chunk per ## section)
# ============================================================

from langchain_text_splitters import MarkdownHeaderTextSplitter

splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("##", "Title")])
doc_splits = splitter.split_text(text_doc[0].page_content)

# Put the section title back in front of the text, so the title words
# (like "Scoring" or "Court") also help the search find the right chunk.
# (Text before the first ## header has no title, so we skip it.)
text_chunks = [
    f"{d.metadata['Title']}. {d.page_content}".strip()
    for d in doc_splits
    if d.metadata.get("Title")
]
print("🔹 Total Chunks:", len(text_chunks))

# ============================================================
# 3. Create Embeddings
# ============================================================

from langchain_huggingface import HuggingFaceEmbeddings

embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True},
)

sample_embedding = embedding_model.embed_query(text_chunks[0])
print("✅ Embedding size:", len(sample_embedding))

# ============================================================
# 4. Create the Vector Database (kept in memory, so re-running never duplicates chunks)
# ============================================================

from langchain_community.vectorstores import Chroma

vector_db = Chroma.from_texts(text_chunks, embedding=embedding_model)
print("✅ Vector database ready")

# ============================================================
# 5. Load the LLM
# ============================================================

from transformers import pipeline

pipe = pipeline("text-generation", model="meta-llama/Llama-3.2-1B-Instruct")
print("✅ Llama model loaded")

# ============================================================
# 6. Retrieval + Generation
# ============================================================

def retrieve_and_generate(query, k=2, threshold=1.0):
    """Find the best chunks, then let Llama answer using only those chunks.
    Lower score = closer match. If nothing is close enough, say "I don't know"."""
    results = vector_db.similarity_search_with_score(query, k=k)
    results = [(doc, score) for doc, score in results if score <= threshold]

    if not results:
        return "I don't know the answer"

    context = "\n\n".join(doc.page_content for doc, _ in results)
    print(f"(Used {len(results)} chunk(s), best score: {results[0][1]:.3f})")

    messages = [
        {
            "role": "system",
            "content": (
                "You are a tennis expert. Answer only using the given context. "
                "If the answer is not in the context, say you don't know."
            ),
        },
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
    ]

    output = pipe(messages, max_new_tokens=150, do_sample=False)
    return output[0]["generated_text"][-1]["content"]

# ============================================================
# 7. Test the RAG Pipeline
# ============================================================

test_questions = [
    "What is tennis?",
    "How does scoring work in a tennis game?",
    "Who won the football World Cup in 2018?",   # not in the knowledge base
]

for ques in test_questions:
    print("\n❓ Q:", ques)
    print("✅ A:", retrieve_and_generate(ques))
