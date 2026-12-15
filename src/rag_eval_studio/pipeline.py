"""End-to-end RAG pipeline with semantic chunking, query transforms, context packing, and caching."""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from rag_eval_studio.cache import QueryCache
from rag_eval_studio.config import Settings, settings
from rag_eval_studio.generation.llm import BaseLLMProvider, build_llm_provider
from rag_eval_studio.ingestion.chunker import DocumentChunker, load_documents_from_directory
from rag_eval_studio.models import (
    Chunk,
    ChunkingStrategy,
    Document,
    QueryTransformMode,
    RAGResponse,
    RetrievalStrategy,
    RetrievedChunk,
)
from rag_eval_studio.retrieval.bm25 import BM25Retriever
from rag_eval_studio.retrieval.context_packer import ContextPacker
from rag_eval_studio.retrieval.embeddings import BaseEmbedder, build_embedder
from rag_eval_studio.retrieval.hybrid import HybridRetriever
from rag_eval_studio.retrieval.query_transform import QueryTransformer
from rag_eval_studio.retrieval.reranker import BaseReranker, build_reranker
from rag_eval_studio.retrieval.vector import DenseVectorRetriever
from rag_eval_studio.storage import IndexStore


class RAGPipeline:
    """Unified RAG orchestrator supporting 3 chunkers, 4 retrieval strategies, PRF/HyDE, and caching."""

    def __init__(
        self,
        cfg: Settings | None = None,
        llm_provider: BaseLLMProvider | None = None,
        embedder: BaseEmbedder | None = None,
        reranker: BaseReranker | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        chunking_strategy: ChunkingStrategy | None = None,
        enable_cache: bool | None = None,
    ) -> None:
        self.cfg = cfg or settings
        self.chunk_size = chunk_size or self.cfg.chunk_size
        self.chunk_overlap = (
            self.cfg.chunk_overlap if chunk_overlap is None else chunk_overlap
        )
        self.chunking_strategy: ChunkingStrategy = (
            chunking_strategy or self.cfg.chunking_strategy
        )
        self.chunker = DocumentChunker(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            strategy=self.chunking_strategy,
        )
        self.embedder = embedder or build_embedder(self.cfg)
        self.reranker = reranker or build_reranker(self.cfg)
        self.bm25 = BM25Retriever()
        self.vector = DenseVectorRetriever(embedder=self.embedder)
        self.hybrid = HybridRetriever(
            bm25=self.bm25,
            vector=self.vector,
            reranker=self.reranker,
            rrf_k=self.cfg.rrf_k,
            alpha=self.cfg.hybrid_alpha,
        )
        self.llm = llm_provider or build_llm_provider(self.cfg)
        self.query_transformer = QueryTransformer(llm=self.llm)
        self.context_packer = ContextPacker(
            max_context_tokens=self.cfg.max_context_tokens,
            lost_in_middle=self.cfg.enable_lost_in_middle,
        )
        self.enable_cache = (
            self.cfg.enable_query_cache if enable_cache is None else enable_cache
        )
        self.cache = QueryCache(
            max_size=self.cfg.cache_max_size,
            ttl_seconds=self.cfg.cache_ttl_seconds,
        )

        self.documents: list[Document] = []
        self.chunks: list[Chunk] = []

        # Lightweight runtime observability counters
        self._total_queries = 0
        self._abstained_queries = 0
        self._strategy_counts: Counter[str] = Counter()
        self._latencies_ms: list[float] = []

    def load_corpus(self, corpus_dir: Path | None = None, recursive: bool = True) -> int:
        """Load and index all supported documents from a directory or file."""
        target = corpus_dir or self.cfg.corpus_dir
        docs = load_documents_from_directory(target, recursive=recursive)
        return self.ingest_documents(docs, replace=True)

    def ingest_documents(self, documents: list[Document], replace: bool = False) -> int:
        """Add, upsert, or replace documents, rebuild indices, and invalidate query cache."""
        if replace:
            self.documents = list(documents)
        else:
            existing_ids = {d.doc_id for d in self.documents}
            for doc in documents:
                if doc.doc_id in existing_ids:
                    self.documents = [d for d in self.documents if d.doc_id != doc.doc_id]
                self.documents.append(doc)
                existing_ids.add(doc.doc_id)

        self.chunks = self.chunker.chunk_documents(self.documents)
        self.hybrid.index(self.chunks)
        self.cache.clear()
        return len(self.chunks)

    def delete_document(self, doc_id: str) -> bool:
        """Remove a document by doc_id, rebuild retrieval indices, and invalidate cache."""
        before = len(self.documents)
        self.documents = [d for d in self.documents if d.doc_id != doc_id]
        if len(self.documents) == before:
            return False
        self.chunks = self.chunker.chunk_documents(self.documents)
        self.hybrid.index(self.chunks)
        self.cache.clear()
        return True

    def rechunk(
        self,
        chunk_size: int,
        chunk_overlap: int,
        chunking_strategy: ChunkingStrategy | None = None,
    ) -> int:
        """Re-chunk loaded documents with new chunking hyperparameters or strategy."""
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        if chunking_strategy is not None:
            self.chunking_strategy = chunking_strategy
        self.chunker = DocumentChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            strategy=self.chunking_strategy,
        )
        self.chunks = self.chunker.chunk_documents(self.documents)
        self.hybrid.index(self.chunks)
        self.cache.clear()
        return len(self.chunks)

    def save_index(self, index_dir: Path | None = None) -> Path:
        """Persist documents, chunks, and dense embeddings to disk."""
        target = index_dir or self.cfg.index_dir
        return IndexStore.save(
            index_dir=target,
            documents=self.documents,
            chunks=self.chunks,
            embeddings=self.vector.embeddings,
            extra_manifest={
                "chunking_strategy": self.chunking_strategy,
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "embedding_provider": self.embedder.provider_name,
                "embedding_model": self.embedder.model_name,
            },
        )

    def load_index(self, index_dir: Path | None = None) -> int:
        """Restore a persisted index from disk without re-chunking."""
        target = index_dir or self.cfg.index_dir
        docs, chunks, embeddings, manifest = IndexStore.load(target)
        self.documents = docs
        self.chunks = chunks
        if "chunking_strategy" in manifest:
            self.chunking_strategy = manifest["chunking_strategy"]
        if "chunk_size" in manifest and "chunk_overlap" in manifest:
            self.chunk_size = int(manifest["chunk_size"])
            self.chunk_overlap = int(manifest["chunk_overlap"])
            self.chunker = DocumentChunker(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                strategy=self.chunking_strategy,
            )
        self.hybrid.index(self.chunks, precomputed_embeddings=embeddings)
        self.cache.clear()
        return len(self.chunks)

    def _raw_retrieve(
        self,
        query: str,
        strategy: RetrievalStrategy,
        top_k: int,
        alpha: float | None,
        rrf_k: int | None,
        filters: dict[str, str] | None,
    ) -> list[RetrievedChunk]:
        if strategy == "bm25":
            return self.bm25.retrieve(query, top_k=top_k, filters=filters)
        if strategy == "vector":
            return self.vector.retrieve(query, top_k=top_k, filters=filters)
        if strategy == "hybrid_rerank":
            return self.hybrid.retrieve(
                query,
                top_k=top_k,
                alpha=alpha,
                rrf_k=rrf_k,
                filters=filters,
                rerank=True,
            )
        return self.hybrid.retrieve(
            query,
            top_k=top_k,
            alpha=alpha,
            rrf_k=rrf_k,
            filters=filters,
            rerank=False,
        )

    def retrieve(
        self,
        query: str,
        strategy: RetrievalStrategy = "hybrid_rerank",
        top_k: int | None = None,
        alpha: float | None = None,
        rrf_k: int | None = None,
        filters: dict[str, str] | None = None,
        query_transform: QueryTransformMode = "none",
    ) -> tuple[list[RetrievedChunk], str | None]:
        """Run retrieval with optional PRF/HyDE query expansion and context packing."""
        k = top_k or self.cfg.default_top_k
        expanded_query: str | None = None
        search_query = query

        if query_transform == "hyde":
            transformed = self.query_transformer.expand_with_hyde(query)
            if transformed != query:
                expanded_query = transformed
                search_query = transformed
        elif query_transform == "prf":
            seed_hits = self._raw_retrieve(
                query=query,
                strategy=strategy,
                top_k=max(k, 3),
                alpha=alpha,
                rrf_k=rrf_k,
                filters=filters,
            )
            transformed = self.query_transformer.expand_with_prf(query, seed_hits)
            if transformed != query:
                expanded_query = transformed
                search_query = transformed

        raw_hits = self._raw_retrieve(
            query=search_query,
            strategy=strategy,
            top_k=k,
            alpha=alpha,
            rrf_k=rrf_k,
            filters=filters,
        )
        packed = self.context_packer.pack(raw_hits)
        return packed, expanded_query

    def query(
        self,
        query: str,
        strategy: RetrievalStrategy = "hybrid_rerank",
        top_k: int | None = None,
        alpha: float | None = None,
        rrf_k: int | None = None,
        filters: dict[str, str] | None = None,
        query_transform: QueryTransformMode = "none",
        use_cache: bool = True,
    ) -> RAGResponse:
        """Execute full retrieve-pack-generate pipeline with optional LRU caching & telemetry."""
        k = top_k or self.cfg.default_top_k
        cache_key = QueryCache.make_key(
            query=query,
            strategy=strategy,
            top_k=k,
            alpha=alpha,
            rrf_k=rrf_k,
            filters=filters,
            query_transform=query_transform,
        )

        if self.enable_cache and use_cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                self._record_telemetry(cached)
                return cached

        t0 = time.perf_counter()
        retrieved, expanded = self.retrieve(
            query=query,
            strategy=strategy,
            top_k=k,
            alpha=alpha,
            rrf_k=rrf_k,
            filters=filters,
            query_transform=query_transform,
        )
        t1 = time.perf_counter()
        generation = self.llm.generate(query=query, chunks=retrieved)
        t2 = time.perf_counter()

        response = RAGResponse(
            query=query,
            expanded_query=expanded,
            strategy=strategy,
            query_transform=query_transform,
            answer=generation.answer,
            abstained=generation.abstained,
            cache_hit=False,
            citations=generation.citations,
            retrieved_chunks=retrieved,
            filters_applied=filters or {},
            retrieval_latency_ms=round((t1 - t0) * 1000, 2),
            generation_latency_ms=round((t2 - t1) * 1000, 2),
            total_latency_ms=round((t2 - t0) * 1000, 2),
            provider=generation.provider,
            model=generation.model,
        )

        if self.enable_cache and use_cache:
            self.cache.put(cache_key, response)

        self._record_telemetry(response)
        return response

    def _record_telemetry(self, response: RAGResponse) -> None:
        self._total_queries += 1
        if response.abstained:
            self._abstained_queries += 1
        self._strategy_counts[response.strategy] += 1
        self._latencies_ms.append(response.total_latency_ms)
        if len(self._latencies_ms) > 2000:
            self._latencies_ms = self._latencies_ms[-1000:]

    def telemetry(self) -> dict[str, Any]:
        """Return runtime observability metrics for `/metrics` and dashboards."""
        lats = self._latencies_ms
        return {
            "documents_indexed": len(self.documents),
            "chunks_indexed": len(self.chunks),
            "chunking_strategy": self.chunking_strategy,
            "chunk_size": self.chunk_size,
            "total_queries": self._total_queries,
            "abstained_queries": self._abstained_queries,
            "abstention_rate": round(self._abstained_queries / self._total_queries, 4)
            if self._total_queries
            else 0.0,
            "avg_latency_ms": round(float(np.mean(lats)), 2) if lats else 0.0,
            "p50_latency_ms": round(float(np.percentile(lats, 50)), 2) if lats else 0.0,
            "p95_latency_ms": round(float(np.percentile(lats, 95)), 2) if lats else 0.0,
            "strategy_usage": dict(self._strategy_counts),
            "cache": self.cache.stats(),
        }
