"""Hybrid retriever combining BM25+ and Dense Vector search via weighted RRF + optional Reranker."""

from __future__ import annotations

import numpy as np

from rag_eval_studio.models import Chunk, RetrievedChunk
from rag_eval_studio.retrieval.bm25 import BM25Retriever
from rag_eval_studio.retrieval.reranker import BaseReranker, CrossSignalReranker
from rag_eval_studio.retrieval.vector import DenseVectorRetriever


class HybridRetriever:
    """Fuses lexical (BM25+) and semantic (dense vector) rankings using weighted RRF."""

    def __init__(
        self,
        bm25: BM25Retriever | None = None,
        vector: DenseVectorRetriever | None = None,
        reranker: BaseReranker | None = None,
        rrf_k: int = 60,
        alpha: float = 0.5,
    ) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0.0 and 1.0")
        self.bm25 = bm25 or BM25Retriever()
        self.vector = vector or DenseVectorRetriever()
        self.reranker = reranker or CrossSignalReranker()
        self.rrf_k = rrf_k
        self.alpha = alpha

    def index(self, chunks: list[Chunk], precomputed_embeddings: np.ndarray | None = None) -> None:
        """Index chunks into both underlying retrievers."""
        self.bm25.index(chunks)
        self.vector.index(chunks, precomputed_embeddings=precomputed_embeddings)

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        alpha: float | None = None,
        rrf_k: int | None = None,
        filters: dict[str, str] | None = None,
        rerank: bool = False,
    ) -> list[RetrievedChunk]:
        """Retrieve candidates from both indices, fuse with weighted RRF, and optionally rerank."""
        if top_k <= 0:
            return []

        w_vector = self.alpha if alpha is None else alpha
        w_bm25 = 1.0 - w_vector
        k = self.rrf_k if rrf_k is None else rrf_k

        candidate_k = max(top_k * 4, 16)
        bm25_hits = self.bm25.retrieve(query, top_k=candidate_k, filters=filters)
        vector_hits = self.vector.retrieve(query, top_k=candidate_k, filters=filters)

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
        fused_pool_size = max(top_k * 3, 10) if rerank else top_k
        stage1_results = [
            RetrievedChunk(
                chunk=chunk_map[cid],
                score=round(score, 6),
                rank=rank,
                retriever="hybrid",
            )
            for rank, (cid, score) in enumerate(ranked[:fused_pool_size], start=1)
        ]

        if rerank:
            return self.reranker.rerank(query=query, candidates=stage1_results, top_k=top_k)
        return stage1_results
