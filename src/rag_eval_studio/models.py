"""Core domain models for documents, chunking, retrieval, generation, evaluation, and tracking."""

from typing import Any, Literal

from pydantic import BaseModel, Field

RetrievalStrategy = Literal["bm25", "vector", "hybrid", "hybrid_rerank"]
ChunkingStrategy = Literal["fixed", "section", "semantic"]
QueryTransformMode = Literal["none", "prf", "hyde"]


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
    abstained: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


class RAGResponse(BaseModel):
    """Full end-to-end RAG response including retrieved evidence and telemetry."""

    query: str
    expanded_query: str | None = None
    strategy: RetrievalStrategy
    query_transform: QueryTransformMode = "none"
    answer: str
    abstained: bool = False
    cache_hit: bool = False
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]
    filters_applied: dict[str, str] = Field(default_factory=dict)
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
    unanswerable: bool = False


class LLMJudgeScore(BaseModel):
    """Optional LLM-as-a-Judge scores on a 0-1 normalized scale."""

    faithfulness: float
    context_relevance: float
    answer_correctness: float
    reasoning: str = ""


class SampleEvalResult(BaseModel):
    """Per-sample evaluation breakdown."""

    sample_id: str
    question: str
    category: str
    unanswerable: bool = False
    abstained: bool = False
    retrieved_doc_ids: list[str]
    relevant_doc_ids: list[str]
    hit_at_k: float
    recall_at_k: float
    precision_at_k: float
    mrr: float
    ndcg_at_k: float
    faithfulness: float
    citation_attribution: float = 0.0
    answer_relevance: float
    rouge_l: float
    citation_precision: float
    abstention_correct: float | None = None
    failure_mode: str = "ok"
    latency_ms: float
    generated_answer: str
    judge_score: LLMJudgeScore | None = None


class StrategyBenchmarkResult(BaseModel):
    """Aggregated benchmark metrics for a single retrieval strategy."""

    strategy: RetrievalStrategy
    chunking_strategy: ChunkingStrategy = "section"
    query_transform: QueryTransformMode = "none"
    top_k: int
    alpha: float | None = None
    chunk_size: int | None = None
    num_samples: int
    avg_hit_at_k: float
    avg_recall_at_k: float
    avg_precision_at_k: float
    avg_mrr: float
    avg_ndcg_at_k: float
    avg_faithfulness: float
    avg_citation_attribution: float = 0.0
    avg_answer_relevance: float
    avg_rouge_l: float
    avg_citation_precision: float
    abstention_accuracy: float | None = None
    avg_latency_ms: float
    p95_latency_ms: float = 0.0
    samples: list[SampleEvalResult] = Field(default_factory=list)


class SweepPoint(BaseModel):
    """Single hyperparameter experiment result in a grid search sweep."""

    strategy: RetrievalStrategy
    chunking_strategy: ChunkingStrategy = "section"
    chunk_size: int
    chunk_overlap: int
    top_k: int
    alpha: float
    avg_recall_at_k: float
    avg_mrr: float
    avg_ndcg_at_k: float
    avg_faithfulness: float
    avg_answer_relevance: float
    avg_latency_ms: float
    composite_score: float


class MetricDelta(BaseModel):
    """Difference between a candidate benchmark run and a baseline run."""

    strategy: str
    metric: str
    baseline: float
    candidate: float
    delta: float
    regressed: bool


class RegressionReport(BaseModel):
    """Comparison of a new benchmark against a saved baseline."""

    passed: bool
    tolerance: float
    deltas: list[MetricDelta] = Field(default_factory=list)
    regressed_samples: list[dict[str, Any]] = Field(default_factory=list)
    improved_samples: list[dict[str, Any]] = Field(default_factory=list)


class ExperimentRunRecord(BaseModel):
    """Persisted benchmark experiment run stored in SQLite."""

    run_id: str
    created_at: str
    git_commit: str
    strategy: str
    chunking_strategy: str
    query_transform: str
    chunk_size: int
    top_k: int
    alpha: float
    num_samples: int
    avg_hit_at_k: float
    avg_recall_at_k: float
    avg_precision_at_k: float
    avg_mrr: float
    avg_ndcg_at_k: float
    avg_faithfulness: float
    avg_citation_attribution: float
    avg_rouge_l: float
    abstention_accuracy: float | None = None
    avg_latency_ms: float
    p95_latency_ms: float
    tag: str = ""
