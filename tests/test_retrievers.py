"""Unit tests for BM25, Dense Vector, Hybrid RRF, Reranker, Metadata Filters, and Abstention."""

import pytest

from rag_eval_studio.models import Chunk
from rag_eval_studio.pipeline import RAGPipeline
from rag_eval_studio.retrieval.bm25 import BM25Retriever
from rag_eval_studio.retrieval.hybrid import HybridRetriever
from rag_eval_studio.retrieval.vector import DenseVectorRetriever


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    return [
        Chunk(
            chunk_id="rag::0",
            doc_id="rag",
            title="Hybrid RAG",
            section="RRF",
            text="Reciprocal Rank Fusion combines BM25 lexical rankings and dense vector rankings.",
            chunk_index=0,
            metadata={"category": "retrieval"},
        ),
        Chunk(
            chunk_id="lora::0",
            doc_id="lora",
            title="LoRA Fine-Tuning",
            section="QLoRA",
            text="QLoRA quantizes frozen base model weights to 4-bit NormalFloat NF4 to save GPU memory.",
            chunk_index=0,
            metadata={"category": "training"},
        ),
        Chunk(
            chunk_id="hnsw::0",
            doc_id="hnsw",
            title="Vector Databases",
            section="HNSW",
            text="HNSW builds a multi-layered proximity graph for low-latency approximate nearest neighbor search.",
            chunk_index=0,
            metadata={"category": "retrieval"},
        ),
        Chunk(
            chunk_id="flash::0",
            doc_id="flash",
            title="Transformers",
            section="FlashAttention",
            text="FlashAttention tiles Q K V blocks in GPU SRAM to accelerate self-attention.",
            chunk_index=0,
            metadata={"category": "inference"},
        ),
    ]


def test_bm25_retrieves_exact_match(sample_chunks: list[Chunk]) -> None:
    retriever = BM25Retriever()
    retriever.index(sample_chunks)

    hits = retriever.retrieve("4-bit NormalFloat NF4 GPU memory", top_k=2)
    assert hits
    assert hits[0].chunk.doc_id == "lora"
    assert hits[0].rank == 1


def test_dense_vector_retriever_finds_relevant_chunk(sample_chunks: list[Chunk]) -> None:
    retriever = DenseVectorRetriever(n_components=3)
    retriever.index(sample_chunks)

    hits = retriever.retrieve("approximate nearest neighbor proximity graph", top_k=2)
    assert hits
    assert hits[0].chunk.doc_id == "hnsw"


def test_hybrid_rrf_and_reranker(sample_chunks: list[Chunk]) -> None:
    hybrid = HybridRetriever(rrf_k=60, alpha=0.5)
    hybrid.index(sample_chunks)

    hits = hybrid.retrieve("Reciprocal Rank Fusion BM25 dense vector", top_k=3, rerank=True)
    assert hits
    assert hits[0].chunk.doc_id == "rag"
    assert hits[0].retriever == "hybrid_rerank"


def test_metadata_filtering_across_retrievers(sample_chunks: list[Chunk]) -> None:
    hybrid = HybridRetriever()
    hybrid.index(sample_chunks)

    hits = hybrid.retrieve("GPU memory attention", top_k=4, filters={"category": "inference"})
    assert hits
    assert all(h.chunk.metadata.get("category") == "inference" for h in hits)


def test_local_llm_abstains_on_out_of_domain_query() -> None:
    pipeline = RAGPipeline()
    pipeline.load_corpus()
    resp = pipeline.query(
        "What was the 1998 maritime shipping tariff for Antarctic krill?",
        strategy="hybrid_rerank",
    )
    assert resp.abstained is True
    assert resp.citations == []


def test_hybrid_alpha_validation() -> None:
    with pytest.raises(ValueError):
        HybridRetriever(alpha=1.5)
