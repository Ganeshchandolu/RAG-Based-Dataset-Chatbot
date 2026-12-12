"""Unit tests for FAISS vector indexing, cosine similarity retrieval, and persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from src.document_builder import DocumentChunk
from src.vector_store import FaissVectorStore


class KeywordBagEmbedder:
    """Deterministic lightweight embedder for fast, offline vector-store unit tests."""

    VOCAB = ("library", "hours", "tuition", "fee", "fafsa", "housing", "pets", "parking")

    def encode(
        self,
        sentences: Sequence[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        vectors = []
        for sentence in sentences:
            lower = sentence.lower()
            counts = [float(lower.count(word)) for word in self.VOCAB]
            # Extra orthogonal dimension for out-of-vocabulary queries so their similarity is 0.0
            oov_dim = 1.0 if sum(counts) == 0.0 else 0.0
            vec = np.array(counts + [oov_dim], dtype=np.float32)
            if normalize_embeddings:
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
            vectors.append(vec)
        return np.vstack(vectors)


def _sample_docs() -> list[DocumentChunk]:
    return [
        DocumentChunk("FAQ-1", 0, "Library hours are 7:30 AM to midnight.", {"doc_id": "FAQ-1"}),
        DocumentChunk("FAQ-2", 1, "Tuition fee and FAFSA financial aid deadline.", {"doc_id": "FAQ-2"}),
        DocumentChunk("FAQ-3", 2, "Housing pets policy allows fish only.", {"doc_id": "FAQ-3"}),
    ]


def test_faiss_build_search_and_save_load(tmp_path: Path) -> None:
    embedder = KeywordBagEmbedder()
    store = FaissVectorStore(embedding_model_name="mock-bag", embedder=embedder)
    store.build_index(_sample_docs())

    assert store.size == 3
    assert store.dimension == len(KeywordBagEmbedder.VOCAB) + 1

    results = store.search("What are the library hours?", top_k=2)
    assert len(results) == 2
    assert results[0].document.doc_id == "FAQ-1"
    assert results[0].score > results[1].score

    saved_dir = store.save(tmp_path / "faiss_idx")
    reloaded = FaissVectorStore.load(saved_dir, embedder=embedder)
    reloaded_results = reloaded.search("pets in housing", top_k=1)
    assert reloaded_results[0].document.doc_id == "FAQ-3"
