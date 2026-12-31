"""Vector retrieval backed by ChromaDB with a pluggable embedder."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Protocol, Sequence

import chromadb

from tennisrag.kb import Chunk


class Embedder(Protocol):
    """Minimal embedding interface used by Retriever."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of document strings."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        ...


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved chunk paired with its distance score (lower is closer)."""

    chunk: Chunk
    score: float


class MiniLMEmbedder:
    """Lazy SentenceTransformer embedder using all-MiniLM-L6-v2 by default."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        normalize_embeddings: bool = True,
        local_files_only: bool = False,
    ) -> None:
        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings
        self.local_files_only = local_files_only
        self._model = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self.model_name,
                local_files_only=self.local_files_only,
            )
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load_model()
        vectors = model.encode(
            list(texts),
            normalize_embeddings=self.normalize_embeddings,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        model = self._load_model()
        vector = model.encode(
            text,
            normalize_embeddings=self.normalize_embeddings,
        )
        return vector.tolist()


class Retriever:
    """In-memory ChromaDB retriever over Chunk objects.

    Uses squared L2 distance (lower score = closer match). For unit-normalized
    embeddings, distance = 2 - 2 * cosine_similarity, ranging from 0 to 4.
    """

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedder: Embedder | None = None,
        collection_name: str | None = None,
    ) -> None:
        self.chunks = list(chunks)
        self.embedder: Embedder = embedder if embedder is not None else MiniLMEmbedder()
        self._client = chromadb.Client()
        name = collection_name or f"tennisrag-{uuid.uuid4().hex}"
        self._collection = self._client.create_collection(
            name=name,
            metadata={"hnsw:space": "l2"},
        )

        if self.chunks:
            texts = [chunk.text for chunk in self.chunks]
            embeddings = self.embedder.embed_documents(texts)
            ids = [f"chunk-{i}" for i in range(len(self.chunks))]
            metadatas = [
                {"title": chunk.title, "content": chunk.content}
                for chunk in self.chunks
            ]
            self._collection.add(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )

    def retrieve(
        self,
        query: str,
        k: int = 2,
        threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        """Return up to ``k`` closest chunks within ``threshold`` distance."""
        if not self.chunks or k <= 0:
            return []

        n_results = min(k, len(self.chunks))
        query_embedding = self.embedder.embed_query(query)
        raw = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["metadatas", "distances"],
        )

        metadatas = raw["metadatas"][0] if raw.get("metadatas") else []
        distances = raw["distances"][0] if raw.get("distances") else []

        results: list[RetrievedChunk] = []
        for meta, dist in zip(metadatas, distances):
            score = float(dist)
            if threshold is not None and score > threshold:
                continue
            chunk = Chunk(title=str(meta["title"]), content=str(meta["content"]))
            results.append(RetrievedChunk(chunk=chunk, score=score))

        results.sort(key=lambda item: item.score)
        return results
