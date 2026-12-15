"""Dense semantic vector retriever supporting pluggable embedding providers & metadata filters."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.preprocessing import normalize

from rag_eval_studio.models import Chunk, RetrievedChunk
from rag_eval_studio.retrieval.bm25 import matches_filters
from rag_eval_studio.retrieval.embeddings import BaseEmbedder, LocalTFIDFSVDEmbedder

EmbedFn = Callable[[list[str]], np.ndarray]


class DenseVectorRetriever:
    """Cosine-similarity vector retriever over dense L2-normalized chunk embeddings."""

    def __init__(
        self,
        n_components: int = 128,
        embedder: BaseEmbedder | None = None,
        embed_fn: EmbedFn | None = None,
    ) -> None:
        self.n_components = n_components
        self.embedder = embedder or LocalTFIDFSVDEmbedder(n_components=n_components)
        self._embed_fn = embed_fn
        self._chunks: list[Chunk] = []
        self._embeddings: np.ndarray | None = None

    @property
    def embeddings(self) -> np.ndarray | None:
        return self._embeddings

    def index(self, chunks: list[Chunk], precomputed_embeddings: np.ndarray | None = None) -> None:
        """Fit/compute L2-normalized dense chunk vectors."""
        self._chunks = list(chunks)
        if not self._chunks:
            self._embeddings = None
            return

        texts = [f"{c.title} | {c.section} | {c.text}" for c in self._chunks]

        if (
            precomputed_embeddings is not None
            and len(precomputed_embeddings) == len(self._chunks)
            and self.embedder.provider_name != "local"
        ):
            self._embeddings = normalize(
                np.asarray(precomputed_embeddings, dtype=np.float32),
                norm="l2",
            )
            return

        if self._embed_fn is not None:
            raw_vectors = np.asarray(self._embed_fn(texts), dtype=np.float32)
            self._embeddings = normalize(raw_vectors, norm="l2")
            return

        self._embeddings = self.embedder.embed_documents(texts)

    def _encode_query(self, query: str) -> np.ndarray:
        if self._embed_fn is not None:
            vec = np.asarray(self._embed_fn([query]), dtype=np.float32)
            return normalize(vec, norm="l2")[0]
        return self.embedder.embed_query(query)

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        filters: dict[str, str] | None = None,
    ) -> list[RetrievedChunk]:
        """Return top_k chunks ranked by cosine similarity, optionally filtered by metadata."""
        if not self._chunks or self._embeddings is None or top_k <= 0:
            return []

        query_vec = self._encode_query(query)
        similarities = self._embeddings @ query_vec
        ranked_indices = np.argsort(similarities)[::-1]

        results: list[RetrievedChunk] = []
        for idx in ranked_indices:
            chunk = self._chunks[int(idx)]
            if filters and not matches_filters(chunk, filters):
                continue
            score = float(similarities[idx])
            if score <= 0.0:
                continue
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=round(score, 6),
                    rank=len(results) + 1,
                    retriever="vector",
                )
            )
            if len(results) >= top_k:
                break
        return results
