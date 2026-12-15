"""Hybrid retriever combining BM25 and Dense Vector search via Reciprocal Rank Fusion."""

from __future__ import annotations

from rag_eval_studio.models import Chunk, RetrievedChunk
from rag_eval_studio.retrieval.bm25 import BM25Retriever
from rag_eval_studio.retrieval.vector import DenseVectorRetriever


class HybridRetriever:
    """Fuses lexical (BM25+) and semantic (dense vector) rankings using weighted RRF."""

    def __init__(
        self,
        bm25: BM25Retriever | None = None,
        vector: DenseVectorRetriever | None = None,
        rrf_k: int = 60,
        alpha: float = 0.5,
    ) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0.0 and 1.0")
        self.bm25 = bm25 or BM25Retriever()
        self.vector = vector or DenseVectorRetriever()
        self.rrf_k = rrf_k
        self.alpha = alpha  # weight on dense vector; (1 - alpha) on BM25

    def index(self, chunks: list[Chunk]) -> None:
        """Index chunks into both underlying retrievers."""
        self.bm25.index(chunks)
        self.vector.index(chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        alpha: float | None = None,
        rrf_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve candidates from both indices and merge via weighted RRF.

        RRF score:
            score(d) = (1 - alpha) / (k + rank_bm25(d)) + alpha / (k + rank_vector(d))
        """
        if top_k <= 0:
            return []

        w_vector = self.alpha if alpha is None else alpha
        w_bm25 = 1.0 - w_vector
        k = self.rrf_k if rrf_k is None else rrf_k

        candidate_k = max(top_k * 3, 12)
        bm25_hits = self.bm25.retrieve(query, top_k=candidate_k)
        vector_hits = self.vector.retrieve(query, top_k=candidate_k)

        fused_scores: dict[str, float] = {}
        chunk_map: dict[str, Chunk] = {}

        for hit in bm25_hits:
            cid = hit.chunk.chunk_id
            chunk_map[cid] = hit.chunk
            fused_scores[cid] = fused_scores.get(cid, 0.0) + w_bm25 / (k + hit.rank)

        for hit in vector_hits:
            cid = hit.chunk.chunk_id
            chunk_map[cid] = hit.chunk
            fused_scores[cid] = fused_scores.get(cid, 0.0) + w_vector / (k + hit.rank)

        ranked = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)
        return [
            RetrievedChunk(
                chunk=chunk_map[cid],
                score=round(score, 6),
                rank=rank,
                retriever="hybrid",
            )
            for rank, (cid, score) in enumerate(ranked[:top_k], start=1)
        ]
