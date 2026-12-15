"""FastAPI application exposing hybrid RAG query, ingestion, and evaluation endpoints."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from rag_eval_studio import __version__
from rag_eval_studio.api.schemas import (
    EvaluateRequest,
    EvaluateResponse,
    HealthResponse,
    IngestDocumentRequest,
    IngestResponse,
    QueryRequest,
)
from rag_eval_studio.evaluation.runner import BenchmarkRunner, load_eval_dataset
from rag_eval_studio.models import Document, RAGResponse
from rag_eval_studio.pipeline import RAGPipeline


def create_app(pipeline: RAGPipeline | None = None) -> FastAPI:
    """Application factory for testing and production deployments."""
    rag_pipeline = pipeline or RAGPipeline()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if not rag_pipeline.documents and rag_pipeline.cfg.corpus_dir.exists():
            rag_pipeline.load_corpus()
        yield

    app = FastAPI(
        title="RAG Eval Studio API",
        description=(
            "Production-grade Hybrid RAG (BM25+ + Dense Vector + Reciprocal Rank Fusion) "
            "and Automated RAG Evaluation Service."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            documents_indexed=len(rag_pipeline.documents),
            chunks_indexed=len(rag_pipeline.chunks),
            llm_provider=rag_pipeline.llm.provider_name,
            llm_model=rag_pipeline.llm.model_name,
        )

    @app.get("/documents", tags=["Ingestion"])
    def list_documents() -> list[dict[str, object]]:
        return [
            {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "source": doc.source,
                "char_count": len(doc.content),
            }
            for doc in rag_pipeline.documents
        ]

    @app.post("/documents/ingest", response_model=IngestResponse, tags=["Ingestion"])
    def ingest_document(payload: IngestDocumentRequest) -> IngestResponse:
        doc = Document(
            doc_id=payload.doc_id,
            title=payload.title,
            content=payload.content,
            source=payload.source,
        )
        chunk_count = rag_pipeline.ingest_documents([doc], replace=False)
        return IngestResponse(
            message=f"Indexed document '{doc.doc_id}' successfully.",
            documents_indexed=len(rag_pipeline.documents),
            chunks_indexed=chunk_count,
        )

    @app.post("/query", response_model=RAGResponse, tags=["RAG"])
    def query_rag(payload: QueryRequest) -> RAGResponse:
        if not rag_pipeline.chunks:
            raise HTTPException(
                status_code=400,
                detail="Knowledge base is empty. Ingest documents before querying.",
            )
        return rag_pipeline.query(
            query=payload.query,
            strategy=payload.strategy,
            top_k=payload.top_k,
            alpha=payload.alpha,
            rrf_k=payload.rrf_k,
        )

    @app.post("/evaluate", response_model=EvaluateResponse, tags=["Evaluation"])
    def evaluate_strategies(payload: EvaluateRequest) -> EvaluateResponse:
        if not rag_pipeline.chunks:
            raise HTTPException(
                status_code=400,
                detail="Knowledge base is empty. Ingest documents before running benchmarks.",
            )
        samples = load_eval_dataset(rag_pipeline.cfg.eval_dataset_path)
        runner = BenchmarkRunner(rag_pipeline)
        results = runner.compare_strategies(
            samples=samples,
            strategies=payload.strategies,
            top_k=payload.top_k,
            alpha=payload.alpha,
        )
        return EvaluateResponse(num_samples=len(samples), results=results)

    return app


app = create_app()
