"""API request and response schemas."""

from pydantic import BaseModel, Field

from rag_eval_studio.models import RetrievalStrategy, StrategyBenchmarkResult


class HealthResponse(BaseModel):
    status: str = "ok"
    documents_indexed: int
    chunks_indexed: int
    llm_provider: str
    llm_model: str


class IngestDocumentRequest(BaseModel):
    doc_id: str = Field(..., min_length=1, examples=["custom_notes"])
    title: str = Field(..., min_length=1, examples=["Custom Engineering Notes"])
    content: str = Field(..., min_length=10)
    source: str = "api"


class IngestResponse(BaseModel):
    message: str
    documents_indexed: int
    chunks_indexed: int


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, examples=["How does Reciprocal Rank Fusion work?"])
    strategy: RetrievalStrategy = "hybrid"
    top_k: int = Field(default=4, ge=1, le=20)
    alpha: float | None = Field(default=None, ge=0.0, le=1.0)
    rrf_k: int | None = Field(default=None, ge=1, le=200)


class EvaluateRequest(BaseModel):
    strategies: list[RetrievalStrategy] = Field(default_factory=lambda: ["bm25", "vector", "hybrid"])
    top_k: int = Field(default=4, ge=1, le=10)
    alpha: float | None = Field(default=None, ge=0.0, le=1.0)


class EvaluateResponse(BaseModel):
    num_samples: int
    results: list[StrategyBenchmarkResult]
