"""End-to-end RAG pipeline orchestrating ingestion, retrieval, and generation."""

from __future__ import annotations

import time
from pathlib import Path

from rag_eval_studio.config import Settings, settings
from rag_eval_studio.generation.llm import BaseLLMProvider, build_llm_provider
from rag_eval_studio.ingestion.chunker import DocumentChunker, load_documents_from_directory
from rag_eval_studio.models import Chunk, Document, RAGResponse, RetrievalStrategy, RetrievedChunk
from rag_eval_studio.retrieval.bm25 import BM25Retriever
from rag_eval_studio.retrieval.hybrid import HybridRetriever
from rag_eval_studio.retrieval.vector import DenseVectorRetriever


class RAGPipeline:
    """Unified interface for indexing documents and running multi-strategy RAG queries."""

    def __init__(
        self,
        cfg: Settings | None = None,
        llm_provider: BaseLLMProvider | None = None,
    ) -> None:
        self.cfg = cfg or settings
        self.chunker = DocumentChunker(
            chunk_size=self.cfg.chunk_size,
            chunk_overlap=self.cfg.chunk_overlap,
        )
        self.bm25 = BM25Retriever()
        self.vector = DenseVectorRetriever()
        self.hybrid = HybridRetriever(
            bm25=self.bm25,
            vector=self.vector,
            rrf_k=self.cfg.rrf_k,
            alpha=self.cfg.hybrid_alpha,
        )
        self.llm = llm_provider or build_llm_provider(self.cfg)
        self.documents: list[Document] = []
        self.chunks: list[Chunk] = []

    def load_corpus(self, corpus_dir: Path | None = None) -> int:
        """Load and index all documents from a directory."""
        target = corpus_dir or self.cfg.corpus_dir
        docs = load_documents_from_directory(target)
        return self.ingest_documents(docs, replace=True)

    def ingest_documents(self, documents: list[Document], replace: bool = False) -> int:
        """Add or replace documents and rebuild retrieval indices."""
        if replace:
            self.documents = list(documents)
        else:
            existing_ids = {d.doc_id for d in self.documents}
            for doc in documents:
                if doc.doc_id in existing_ids:
                    self.documents = [d for d in self.documents if d.doc_id != doc.doc_id]
                self.documents.append(doc)

        self.chunks = self.chunker.chunk_documents(self.documents)
        self.hybrid.index(self.chunks)
        return len(self.chunks)

    def retrieve(
        self,
        query: str,
        strategy: RetrievalStrategy = "hybrid",
        top_k: int | None = None,
        alpha: float | None = None,
        rrf_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Run retrieval using the selected strategy (bm25, vector, or hybrid)."""
        k = top_k or self.cfg.default_top_k
        if strategy == "bm25":
            return self.bm25.retrieve(query, top_k=k)
        if strategy == "vector":
            return self.vector.retrieve(query, top_k=k)
        return self.hybrid.retrieve(query, top_k=k, alpha=alpha, rrf_k=rrf_k)

    def query(
        self,
        query: str,
        strategy: RetrievalStrategy = "hybrid",
        top_k: int | None = None,
        alpha: float | None = None,
        rrf_k: int | None = None,
    ) -> RAGResponse:
        """Execute full retrieve-then-generate pipeline with latency instrumentation."""
        t0 = time.perf_counter()
        retrieved = self.retrieve(
            query=query,
            strategy=strategy,
            top_k=top_k,
            alpha=alpha,
            rrf_k=rrf_k,
        )
        t1 = time.perf_counter()
        generation = self.llm.generate(query=query, chunks=retrieved)
        t2 = time.perf_counter()

        retrieval_ms = round((t1 - t0) * 1000, 2)
        generation_ms = round((t2 - t1) * 1000, 2)
        total_ms = round((t2 - t0) * 1000, 2)

        return RAGResponse(
            query=query,
            strategy=strategy,
            answer=generation.answer,
            citations=generation.citations,
            retrieved_chunks=retrieved,
            retrieval_latency_ms=retrieval_ms,
            generation_latency_ms=generation_ms,
            total_latency_ms=total_ms,
            provider=generation.provider,
            model=generation.model,
        )
