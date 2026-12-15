"""Two-stage retrieval rerankers (local cross-signal reranker & Cohere Rerank API)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import httpx

from rag_eval_studio.config import Settings
from rag_eval_studio.models import RetrievedChunk
from rag_eval_studio.retrieval.bm25 import tokenize


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


class BaseReranker(ABC):
    """Abstract second-stage reranker for candidate chunks."""

    name: str = "base"

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 4,
    ) -> list[RetrievedChunk]:
        """Re-score and re-order candidate chunks for the given query."""


class CrossSignalReranker(BaseReranker):
    """Fast local second-stage reranker combining term coverage, bigram proximity, and heading alignment."""

    name = "cross-signal-local"

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 4,
    ) -> list[RetrievedChunk]:
        if not candidates or top_k <= 0:
            return []

        q_tokens = tokenize(query)
        q_set = set(q_tokens)
        q_bigrams = _bigrams(q_tokens)
        max_stage1 = max((c.score for c in candidates), default=1.0) or 1.0

        rescored: list[tuple[float, RetrievedChunk]] = []
        for candidate in candidates:
            chunk = candidate.chunk
            body_tokens = tokenize(chunk.text)
            heading_tokens = set(tokenize(f"{chunk.title} {chunk.section}"))
            all_chunk_tokens = set(body_tokens) | heading_tokens

            # 1. Query term coverage across body + heading
            coverage = len(q_set & all_chunk_tokens) / max(len(q_set), 1)
            # 2. Bigram proximity overlap (captures multi-word technical phrases)
            chunk_bigrams = _bigrams(tokenize(f"{chunk.title} {chunk.section} {chunk.text}"))
            bigram_score = (len(q_bigrams & chunk_bigrams) / len(q_bigrams)) if q_bigrams else 0.0
            # 3. Title & section heading precision
            heading_overlap = len(q_set & heading_tokens) / max(len(q_set), 1)
            # 4. Normalized Stage-1 RRF prior
            stage1_norm = candidate.score / max_stage1

            final_score = (
                0.40 * coverage
                + 0.25 * bigram_score
                + 0.15 * heading_overlap
                + 0.20 * stage1_norm
            )
            rescored.append((final_score, candidate))

        rescored.sort(key=lambda item: item[0], reverse=True)
        return [
            RetrievedChunk(
                chunk=cand.chunk,
                score=round(score, 6),
                rank=rank,
                retriever="hybrid_rerank",
            )
            for rank, (score, cand) in enumerate(rescored[:top_k], start=1)
        ]


class CohereReranker(BaseReranker):
    """Cohere Rerank REST API provider via httpx."""

    name = "cohere-rerank"

    def __init__(self, api_key: str, model: str = "rerank-v3.5") -> None:
        self.api_key = api_key
        self.model = model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 4,
    ) -> list[RetrievedChunk]:
        if not candidates or top_k <= 0:
            return []
        response = httpx.post(
            "https://api.cohere.com/v2/rerank",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "query": query,
                "documents": [f"{c.chunk.title} — {c.chunk.section}\n{c.chunk.text}" for c in candidates],
                "top_n": min(top_k, len(candidates)),
            },
            timeout=30.0,
        )
        response.raise_for_status()
        items = response.json()["results"]
        return [
            RetrievedChunk(
                chunk=candidates[item["index"]].chunk,
                score=round(float(item["relevance_score"]), 6),
                rank=rank,
                retriever="hybrid_rerank",
            )
            for rank, item in enumerate(items, start=1)
        ]


def build_reranker(cfg: Settings) -> BaseReranker:
    """Return Cohere reranker if configured, else the built-in local CrossSignalReranker."""
    if cfg.cohere_api_key:
        return CohereReranker(api_key=cfg.cohere_api_key, model=cfg.cohere_rerank_model)
    return CrossSignalReranker()
