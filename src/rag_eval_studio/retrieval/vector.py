"""Dense semantic vector retriever using TF-IDF + Latent Semantic Analysis (SVD).

Runs 100% locally with zero external API keys or multi-gigabyte model downloads,
while supporting pluggable custom embedding functions (e.g., OpenAI or Gemini embeddings).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from rag_eval_studio.models import Chunk, RetrievedChunk

EmbedFn = Callable[[list[str]], np.ndarray]


class DenseVectorRetriever:
    """Cosine-similarity vector retriever over dense chunk embeddings."""

    def __init__(self, n_components: int = 128, embed_fn: EmbedFn | None = None) -> None:
        self.n_components = n_components
        self._embed_fn = embed_fn
        self._chunks: list[Chunk] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None
        self._embeddings: np.ndarray | None = None

    def index(self, chunks: list[Chunk]) -> None:
        """Fit embedding space and precompute L2-normalized dense chunk vectors."""
        self._chunks = list(chunks)
        if not self._chunks:
            self._embeddings = None
            return

        texts = [f"{c.title} | {c.section} | {c.text}" for c in self._chunks]

        if self._embed_fn is not None:
            raw_vectors = np.asarray(self._embed_fn(texts), dtype=np.float32)
            self._embeddings = normalize(raw_vectors, norm="l2")
            return

        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
            min_df=1,
            max_features=8192,
        )
        tfidf_matrix = self._vectorizer.fit_transform(texts)

        max_dim = min(tfidf_matrix.shape[0] - 1, tfidf_matrix.shape[1] - 1)
        if max_dim >= 2:
            dims = min(self.n_components, max_dim)
            self._svd = TruncatedSVD(n_components=dims, random_state=42)
            dense = self._svd.fit_transform(tfidf_matrix)
            self._embeddings = normalize(dense, norm="l2")
        else:
            self._svd = None
            self._embeddings = normalize(tfidf_matrix.toarray(), norm="l2")

    def _encode_query(self, query: str) -> np.ndarray:
        if self._embed_fn is not None:
            vec = np.asarray(self._embed_fn([query]), dtype=np.float32)
            return normalize(vec, norm="l2")[0]

        assert self._vectorizer is not None
        q_tfidf = self._vectorizer.transform([query])
        q_dense = self._svd.transform(q_tfidf) if self._svd is not None else q_tfidf.toarray()
        return normalize(q_dense, norm="l2")[0]

    def retrieve(self, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        """Return top_k chunks ranked by cosine similarity."""
        if not self._chunks or self._embeddings is None or top_k <= 0:
            return []

        query_vec = self._encode_query(query)
        similarities = self._embeddings @ query_vec
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results: list[RetrievedChunk] = []
        for rank, idx in enumerate(top_indices, start=1):
            score = float(similarities[idx])
            if score <= 0.0:
                continue
            results.append(
                RetrievedChunk(
                    chunk=self._chunks[int(idx)],
                    score=round(score, 6),
                    rank=rank,
                    retriever="vector",
                )
            )
        return results
