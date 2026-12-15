"""Core domain models for documents, retrieval, generation, and evaluation."""

from typing import Any, Literal

from pydantic import BaseModel, Field

RetrievalStrategy = Literal["bm25", "vector", "hybrid"]


class Document(BaseModel):
    """Raw input document prior to chunking."""

    doc_id: str
    title: str
    content: str
    source: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """Indexed text chunk linked back to its source document."""

    chunk_id: str
    doc_id: str
    title: str
    section: str = ""
    text: str
    chunk_index: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """A chunk returned by a retriever along with its relevance score and rank."""

    chunk: Chunk
    score: float
    rank: int
    retriever: str


class Citation(BaseModel):
    """Inline citation referencing a retrieved chunk."""

    index: int
    chunk_id: str
    doc_id: str
    title: str
    section: str = ""
    snippet: str


class GenerationResult(BaseModel):
    """Output from an LLM provider."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


class RAGResponse(BaseModel):
    """Full end-to-end RAG response including retrieved evidence and telemetry."""

    query: str
    strategy: RetrievalStrategy
    answer: str
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    provider: str
    model: str


class EvalSample(BaseModel):
    """Single golden evaluation item for benchmarking retrieval and generation."""

    sample_id: str
    question: str
    relevant_doc_ids: list[str]
    reference_answer: str
    category: str = "general"


class SampleEvalResult(BaseModel):
    """Per-sample evaluation breakdown."""

    sample_id: str
    question: str
    category: str
    retrieved_doc_ids: list[str]
    relevant_doc_ids: list[str]
    recall_at_k: float
    precision_at_k: float
    mrr: float
    ndcg_at_k: float
    faithfulness: float
    answer_relevance: float
    citation_precision: float
    latency_ms: float
    generated_answer: str


class StrategyBenchmarkResult(BaseModel):
    """Aggregated benchmark metrics for a single retrieval strategy."""

    strategy: RetrievalStrategy
    top_k: int
    num_samples: int
    avg_recall_at_k: float
    avg_precision_at_k: float
    avg_mrr: float
    avg_ndcg_at_k: float
    avg_faithfulness: float
    avg_answer_relevance: float
    avg_citation_precision: float
    avg_latency_ms: float
    samples: list[SampleEvalResult] = Field(default_factory=list)
