"""End-to-end RAG pipeline orchestrating ingestion, persistence, retrieval, reranking, and generation."""

from __future__ import annotations

import time
from pathlib import Path

from rag_eval_studio.config import Settings, settings
from rag_eval_studio.generation.llm import BaseLLMProvider, build_llm_provider
from rag_eval_studio.ingestion.chunker import DocumentChunker, load_documents_from_directory
from rag_eval_studio.models import Chunk, Document, RAGResponse, RetrievalStrategy, RetrievedChunk
from rag_eval_studio.retrieval.bm25 import BM25Retriever
from rag_eval_studio.retrieval.embeddings import BaseEmbedder, build_embedder
from rag_eval_studio.retrieval.hybrid import HybridRetriever
from rag_eval_studio.retrieval.reranker import BaseReranker, build_reranker
from rag_eval_studio.retrieval.vector import DenseVectorRetriever
from rag_eval_studio.storage import IndexStore


class RAGPipeline:
    """Unified interface for indexing documents, persisting state, and running multi-strategy RAG."""

    def __init__(
        self,
        cfg: Settings | None = None,
        llm_provider: BaseLLMProvider | None = None,
        embedder: BaseEmbedder | None = None,
        reranker: BaseReranker | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        self.cfg = cfg or settings
        self.chunk_size = chunk_size or self.cfg.chunk_size
        self.chunk_overlap = (
            self.cfg.chunk_overlap if chunk_overlap is None else chunk_overlap
        )
        self.chunker = DocumentChunker(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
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
        self.documents: list[Document] = []
        self.chunks: list[Chunk] = []

    def load_corpus(self, corpus_dir: Path | None = None, recursive: bool = True) -> int:
        """Load and index all supported documents from a directory or file."""
        target = corpus_dir or self.cfg.corpus_dir
        docs = load_documents_from_directory(target, recursive=recursive)
        return self.ingest_documents(docs, replace=True)

    def ingest_documents(self, documents: list[Document], replace: bool = False) -> int:
        """Add, upsert, or replace documents and rebuild retrieval indices."""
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
        return len(self.chunks)

    def delete_document(self, doc_id: str) -> bool:
        """Remove a document by doc_id and rebuild retrieval indices."""
        before = len(self.documents)
        self.documents = [d for d in self.documents if d.doc_id != doc_id]
        if len(self.documents) == before:
            return False
        self.chunks = self.chunker.chunk_documents(self.documents)
        self.hybrid.index(self.chunks)
        return True

    def rechunk(self, chunk_size: int, chunk_overlap: int) -> int:
        """Re-chunk currently loaded documents with new chunking hyperparameters."""
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.chunks = self.chunker.chunk_documents(self.documents)
        self.hybrid.index(self.chunks)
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
        if "chunk_size" in manifest and "chunk_overlap" in manifest:
            self.chunk_size = int(manifest["chunk_size"])
            self.chunk_overlap = int(manifest["chunk_overlap"])
            self.chunker = DocumentChunker(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
        self.hybrid.index(self.chunks, precomputed_embeddings=embeddings)
        return len(self.chunks)

    def retrieve(
        self,
        query: str,
        strategy: RetrievalStrategy = "hybrid",
        top_k: int | None = None,
        alpha: float | None = None,
        rrf_k: int | None = None,
        filters: dict[str, str] | None = None,
    ) -> list[RetrievedChunk]:
        """Run retrieval using bm25, vector, hybrid, or hybrid_rerank."""
        k = top_k or self.cfg.default_top_k
        if strategy == "bm25":
            return self.bm25.retrieve(query, top_k=k, filters=filters)
        if strategy == "vector":
            return self.vector.retrieve(query, top_k=k, filters=filters)
        if strategy == "hybrid_rerank":
            return self.hybrid.retrieve(
                query,
                top_k=k,
                alpha=alpha,
                rrf_k=rrf_k,
                filters=filters,
                rerank=True,
            )
        return self.hybrid.retrieve(
            query,
            top_k=k,
            alpha=alpha,
            rrf_k=rrf_k,
            filters=filters,
            rerank=False,
        )

    def query(
        self,
        query: str,
        strategy: RetrievalStrategy = "hybrid",
        top_k: int | None = None,
        alpha: float | None = None,
        rrf_k: int | None = None,
        filters: dict[str, str] | None = None,
    ) -> RAGResponse:
        """Execute full retrieve-then-generate pipeline with latency instrumentation."""
        t0 = time.perf_counter()
        retrieved = self.retrieve(
            query=query,
            strategy=strategy,
            top_k=top_k,
            alpha=alpha,
            rrf_k=rrf_k,
            filters=filters,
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
            abstained=generation.abstained,
            citations=generation.citations,
            retrieved_chunks=retrieved,
            filters_applied=filters or {},
            retrieval_latency_ms=retrieval_ms,
            generation_latency_ms=generation_ms,
            total_latency_ms=total_ms,
            provider=generation.provider,
            model=generation.model,
        )
