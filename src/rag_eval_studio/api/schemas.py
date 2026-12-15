"""API request and response schemas."""

from typing import Any

from pydantic import BaseModel, Field

from rag_eval_studio.models import (
    ChunkingStrategy,
    EvalSample,
    ExperimentRunRecord,
    QueryTransformMode,
    RAGResponse,
    RetrievalStrategy,
    StrategyBenchmarkResult,
    SweepPoint,
)


class HealthResponse(BaseModel):
    status: str = "ok"
    documents_indexed: int
    chunks_indexed: int
    chunking_strategy: ChunkingStrategy
    llm_provider: str
    llm_model: str
    embedding_provider: str
    embedding_model: str
    reranker: str


class IngestDocumentRequest(BaseModel):
    doc_id: str = Field(..., min_length=1, examples=["custom_notes"])
    title: str = Field(..., min_length=1, examples=["Custom Engineering Notes"])
    content: str = Field(..., min_length=10)
    source: str = "api"
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestResponse(BaseModel):
    message: str
    documents_indexed: int
    chunks_indexed: int


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, examples=["How does Reciprocal Rank Fusion work?"])
    strategy: RetrievalStrategy = "hybrid_rerank"
    top_k: int = Field(default=4, ge=1, le=20)
    alpha: float | None = Field(default=None, ge=0.0, le=1.0)
    rrf_k: int | None = Field(default=None, ge=1, le=200)
    filters: dict[str, str] | None = Field(
        default=None,
        examples=[{"category": "retrieval"}],
    )
    query_transform: QueryTransformMode = "none"
    use_cache: bool = True


class BatchQueryRequest(BaseModel):
    queries: list[QueryRequest] = Field(..., min_length=1, max_length=50)


class BatchQueryResponse(BaseModel):
    count: int
    responses: list[RAGResponse]


class EvaluateRequest(BaseModel):
    strategies: list[RetrievalStrategy] = Field(
        default_factory=lambda: ["bm25", "vector", "hybrid", "hybrid_rerank"]
    )
    top_k: int = Field(default=4, ge=1, le=10)
    alpha: float | None = Field(default=None, ge=0.0, le=1.0)
    query_transform: QueryTransformMode = "none"
    use_llm_judge: bool = False
    log_run: bool = False
    tag: str = ""


class EvaluateResponse(BaseModel):
    num_samples: int
    results: list[StrategyBenchmarkResult]


class SweepRequest(BaseModel):
    strategy: RetrievalStrategy = "hybrid_rerank"
    chunking_strategies: list[ChunkingStrategy] = Field(default_factory=lambda: ["section"])
    chunk_sizes: list[int] = Field(default_factory=lambda: [300, 450, 650])
    alphas: list[float] = Field(default_factory=lambda: [0.25, 0.5, 0.75])
    top_ks: list[int] = Field(default_factory=lambda: [3, 5])


class SweepResponse(BaseModel):
    num_configs: int
    best_config: SweepPoint | None
    results: list[SweepPoint]


class GenerateEvalRequest(BaseModel):
    max_samples: int = Field(default=10, ge=2, le=50)
    use_llm: bool = False
    include_unanswerable: bool = True


class GenerateEvalResponse(BaseModel):
    num_samples: int
    samples: list[EvalSample]


class ExperimentHistoryResponse(BaseModel):
    count: int
    runs: list[ExperimentRunRecord]
