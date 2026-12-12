"""Sentence-Transformers embedding generation and FAISS vector similarity index."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

# Prevent OpenMP runtime conflicts on Windows when combining PyTorch and FAISS.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import faiss
import numpy as np

from src.config import DEFAULT_EMBEDDING_MODEL
from src.document_builder import DocumentChunk


class TextEmbedder(Protocol):
    """Protocol for text embedding models (supports SentenceTransformer and test doubles)."""

    def encode(
        self,
        sentences: Sequence[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Encode a sequence of strings into a 2D float32 numpy array."""
        ...


@dataclass(frozen=True)
class RetrievedRecord:
    """A retrieved document paired with its cosine similarity score and 1-based rank."""

    document: DocumentChunk
    score: float
    rank: int


_MODEL_CACHE: dict[str, TextEmbedder] = {}


def get_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> TextEmbedder:
    """Load and cache a SentenceTransformer model, preferring the local cache for speed."""
    if model_name not in _MODEL_CACHE:
        from sentence_transformers import SentenceTransformer

        try:
            _MODEL_CACHE[model_name] = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _MODEL_CACHE[model_name]


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Ensure embeddings are float32 and L2-normalized for cosine similarity via IndexFlatIP."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


class FaissVectorStore:
    """In-memory and serializable FAISS vector store using exact cosine similarity."""

    def __init__(
        self,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        embedder: TextEmbedder | None = None,
    ) -> None:
        self.embedding_model_name = embedding_model_name
        self._embedder = embedder
        self._index: faiss.IndexFlatIP | None = None
        self._documents: list[DocumentChunk] = []

    @property
    def embedder(self) -> TextEmbedder:
        if self._embedder is None:
            self._embedder = get_embedding_model(self.embedding_model_name)
        return self._embedder

    @property
    def size(self) -> int:
        return len(self._documents)

    @property
    def dimension(self) -> int:
        return int(self._index.d) if self._index is not None else 0

    def build_index(self, documents: Sequence[DocumentChunk]) -> None:
        """Encode all documents and populate a fresh FAISS IndexFlatIP."""
        if not documents:
            raise ValueError("Cannot build a vector index from an empty document list.")

        texts = [doc.text for doc in documents]
        raw_embeddings = self.embedder.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        embeddings = _l2_normalize(raw_embeddings)

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        self._index = index
        self._documents = list(documents)

    def search(self, query: str, top_k: int = 4) -> list[RetrievedRecord]:
        """Embed the query and retrieve the top-k most similar dataset records."""
        if self._index is None or not self._documents:
            raise RuntimeError("Vector index has not been built yet.")
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        k = max(1, min(top_k, len(self._documents)))
        raw_query_vec = self.embedder.encode(
            [cleaned_query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        query_vec = _l2_normalize(raw_query_vec)

        scores, indices = self._index.search(query_vec, k)
        results: list[RetrievedRecord] = []
        for rank_idx, (score, doc_idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if doc_idx < 0 or doc_idx >= len(self._documents):
                continue
            results.append(
                RetrievedRecord(
                    document=self._documents[int(doc_idx)],
                    score=float(score),
                    rank=rank_idx,
                )
            )
        return results

    def save(self, directory: str | Path) -> Path:
        """Persist the FAISS index and document chunks to disk."""
        if self._index is None:
            raise RuntimeError("No index available to save.")
        target_dir = Path(directory)
        target_dir.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self._index, str(target_dir / "index.faiss"))
        payload = {
            "embedding_model_name": self.embedding_model_name,
            "documents": [
                {
                    "doc_id": doc.doc_id,
                    "row_index": doc.row_index,
                    "text": doc.text,
                    "metadata": doc.metadata,
                }
                for doc in self._documents
            ],
        }
        (target_dir / "documents.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return target_dir

    @classmethod
    def load(
        cls,
        directory: str | Path,
        embedder: TextEmbedder | None = None,
    ) -> "FaissVectorStore":
        """Reload a persisted FAISS index and document metadata from disk."""
        source_dir = Path(directory)
        index_path = source_dir / "index.faiss"
        docs_path = source_dir / "documents.json"
        if not index_path.exists() or not docs_path.exists():
            raise FileNotFoundError(f"Saved vector store not found in {source_dir}")

        payload = json.loads(docs_path.read_text(encoding="utf-8"))
        store = cls(
            embedding_model_name=payload["embedding_model_name"],
            embedder=embedder,
        )
        store._index = faiss.read_index(str(index_path))
        store._documents = [
            DocumentChunk(
                doc_id=item["doc_id"],
                row_index=item["row_index"],
                text=item["text"],
                metadata=item["metadata"],
            )
            for item in payload["documents"]
        ]
        return store
