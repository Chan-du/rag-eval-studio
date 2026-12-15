"""FastAPI service: Hybrid RAG, SSE streaming, batch querying, telemetry, sweeps & experiment history."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from rag_eval_studio import __version__
from rag_eval_studio.api.schemas import (
    BatchQueryRequest,
    BatchQueryResponse,
    EvaluateRequest,
    EvaluateResponse,
    ExperimentHistoryResponse,
    GenerateEvalRequest,
    GenerateEvalResponse,
    HealthResponse,
    IngestDocumentRequest,
    IngestResponse,
    QueryRequest,
    SweepRequest,
    SweepResponse,
)
from rag_eval_studio.evaluation.runner import BenchmarkRunner, load_eval_dataset
from rag_eval_studio.evaluation.synth import SyntheticEvalGenerator
from rag_eval_studio.ingestion.chunker import load_document_from_bytes
from rag_eval_studio.models import Document, RAGResponse
from rag_eval_studio.pipeline import RAGPipeline
from rag_eval_studio.tracking import ExperimentTracker


def create_app(pipeline: RAGPipeline | None = None) -> FastAPI:
    """Application factory for testing and production deployments."""
    rag_pipeline = pipeline or RAGPipeline()
    tracker = ExperimentTracker(rag_pipeline.cfg.tracker_db_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if not rag_pipeline.documents:
            if (rag_pipeline.cfg.index_dir / "documents.json").exists():
                rag_pipeline.load_index()
            elif rag_pipeline.cfg.corpus_dir.exists():
                rag_pipeline.load_corpus()
        yield

    app = FastAPI(
        title="RAG Eval Studio API",
        description=(
            "Production-grade Hybrid RAG (BM25+ + Dense Vector + RRF + Reranker), "
            "SSE Streaming, Semantic Chunking, Query Caching, Hyperparameter Sweeps, "
            "Experiment Tracking, and Automated RAG Evaluation."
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

    @app.middleware("http")
    async def add_process_time_header(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        return response

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            documents_indexed=len(rag_pipeline.documents),
            chunks_indexed=len(rag_pipeline.chunks),
            chunking_strategy=rag_pipeline.chunking_strategy,
            llm_provider=rag_pipeline.llm.provider_name,
            llm_model=rag_pipeline.llm.model_name,
            embedding_provider=rag_pipeline.embedder.provider_name,
            embedding_model=rag_pipeline.embedder.model_name,
            reranker=rag_pipeline.reranker.name,
        )

    @app.get("/metrics", tags=["System"])
    def metrics() -> dict[str, object]:
        return rag_pipeline.telemetry()

    @app.get("/documents", tags=["Ingestion"])
    def list_documents() -> list[dict[str, object]]:
        return [
            {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "source": doc.source,
                "metadata": doc.metadata,
                "char_count": len(doc.content),
                "chunk_count": sum(1 for c in rag_pipeline.chunks if c.doc_id == doc.doc_id),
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
            metadata=payload.metadata,
        )
        chunk_count = rag_pipeline.ingest_documents([doc], replace=False)
        return IngestResponse(
            message=f"Indexed document '{doc.doc_id}' successfully.",
            documents_indexed=len(rag_pipeline.documents),
            chunks_indexed=chunk_count,
        )

    @app.post("/documents/upload", response_model=IngestResponse, tags=["Ingestion"])
    async def upload_document(
        file: UploadFile = File(...),
        category: str | None = Form(default=None),
    ) -> IngestResponse:
        filename = file.filename or "uploaded.txt"
        data = await file.read()
        try:
            docs = load_document_from_bytes(
                filename=filename,
                data=data,
                base_metadata={"category": category} if category else None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not docs:
            raise HTTPException(status_code=400, detail="No extractable text found in uploaded file.")

        chunk_count = rag_pipeline.ingest_documents(docs, replace=False)
        return IngestResponse(
            message=f"Uploaded and indexed '{filename}' ({len(docs)} document(s)).",
            documents_indexed=len(rag_pipeline.documents),
            chunks_indexed=chunk_count,
        )

    @app.delete("/documents/{doc_id}", response_model=IngestResponse, tags=["Ingestion"])
    def delete_document(doc_id: str) -> IngestResponse:
        deleted = rag_pipeline.delete_document(doc_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        return IngestResponse(
            message=f"Deleted document '{doc_id}' and rebuilt index.",
            documents_indexed=len(rag_pipeline.documents),
            chunks_indexed=len(rag_pipeline.chunks),
        )

    @app.post("/index/save", tags=["Persistence"])
    def save_index() -> dict[str, object]:
        saved_dir = rag_pipeline.save_index()
        return {
            "message": "Persisted index to disk.",
            "index_dir": str(saved_dir),
            "documents_indexed": len(rag_pipeline.documents),
            "chunks_indexed": len(rag_pipeline.chunks),
        }

    @app.post("/index/load", tags=["Persistence"])
    def load_index() -> dict[str, object]:
        try:
            chunk_count = rag_pipeline.load_index()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "message": "Loaded persisted index from disk.",
            "documents_indexed": len(rag_pipeline.documents),
            "chunks_indexed": chunk_count,
        }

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
            filters=payload.filters,
            query_transform=payload.query_transform,
            use_cache=payload.use_cache,
        )

    @app.post("/query/batch", response_model=BatchQueryResponse, tags=["RAG"])
    def batch_query_rag(payload: BatchQueryRequest) -> BatchQueryResponse:
        if not rag_pipeline.chunks:
            raise HTTPException(status_code=400, detail="Knowledge base is empty.")
        responses = [
            rag_pipeline.query(
                query=item.query,
                strategy=item.strategy,
                top_k=item.top_k,
                alpha=item.alpha,
                rrf_k=item.rrf_k,
                filters=item.filters,
                query_transform=item.query_transform,
                use_cache=item.use_cache,
            )
            for item in payload.queries
        ]
        return BatchQueryResponse(count=len(responses), responses=responses)

    @app.post("/query/stream", tags=["RAG"])
    def stream_query_rag(payload: QueryRequest) -> StreamingResponse:
        """Stream retrieved evidence first, then answer tokens via Server-Sent Events (SSE)."""
        if not rag_pipeline.chunks:
            raise HTTPException(status_code=400, detail="Knowledge base is empty.")

        def event_generator() -> Iterator[str]:
            response = rag_pipeline.query(
                query=payload.query,
                strategy=payload.strategy,
                top_k=payload.top_k,
                alpha=payload.alpha,
                rrf_k=payload.rrf_k,
                filters=payload.filters,
                query_transform=payload.query_transform,
                use_cache=payload.use_cache,
            )
            retrieval_payload = {
                "strategy": response.strategy,
                "cache_hit": response.cache_hit,
                "retrieval_latency_ms": response.retrieval_latency_ms,
                "citations": [c.model_dump() for c in response.citations],
            }
            yield f"event: retrieval\ndata: {json.dumps(retrieval_payload)}\n\n"

            for token in response.answer.split(" "):
                yield f"event: token\ndata: {json.dumps({'token': token + ' '})}\n\n"

            done_payload = {
                "abstained": response.abstained,
                "total_latency_ms": response.total_latency_ms,
                "provider": response.provider,
                "model": response.model,
            }
            yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    @app.post("/evaluate", response_model=EvaluateResponse, tags=["Evaluation"])
    def evaluate_strategies(payload: EvaluateRequest) -> EvaluateResponse:
        if not rag_pipeline.chunks:
            raise HTTPException(status_code=400, detail="Knowledge base is empty.")
        samples = load_eval_dataset(rag_pipeline.cfg.eval_dataset_path)
        runner = BenchmarkRunner(rag_pipeline, tracker=tracker)
        results = runner.compare_strategies(
            samples=samples,
            strategies=payload.strategies,
            top_k=payload.top_k,
            alpha=payload.alpha,
            query_transform=payload.query_transform,
            use_llm_judge=payload.use_llm_judge,
            log_run=payload.log_run,
            tag=payload.tag,
        )
        return EvaluateResponse(num_samples=len(samples), results=results)

    @app.post("/sweep", response_model=SweepResponse, tags=["Evaluation"])
    def sweep_hyperparameters(payload: SweepRequest) -> SweepResponse:
        if not rag_pipeline.chunks:
            raise HTTPException(status_code=400, detail="Knowledge base is empty.")
        samples = load_eval_dataset(rag_pipeline.cfg.eval_dataset_path)
        runner = BenchmarkRunner(rag_pipeline)
        points = runner.run_hyperparameter_sweep(
            samples=samples,
            chunk_sizes=payload.chunk_sizes,
            alphas=payload.alphas,
            top_ks=payload.top_ks,
            chunking_strategies=payload.chunking_strategies,
            strategy=payload.strategy,
        )
        return SweepResponse(
            num_configs=len(points),
            best_config=points[0] if points else None,
            results=points,
        )

    @app.post("/eval-dataset/generate", response_model=GenerateEvalResponse, tags=["Evaluation"])
    def generate_eval_dataset(payload: GenerateEvalRequest) -> GenerateEvalResponse:
        if not rag_pipeline.chunks:
            raise HTTPException(status_code=400, detail="Knowledge base is empty.")
        generator = SyntheticEvalGenerator(llm=rag_pipeline.llm)
        samples = generator.generate(
            chunks=rag_pipeline.chunks,
            max_samples=payload.max_samples,
            use_llm=payload.use_llm,
            include_unanswerable=payload.include_unanswerable,
        )
        return GenerateEvalResponse(num_samples=len(samples), samples=samples)

    @app.get("/experiments", response_model=ExperimentHistoryResponse, tags=["Evaluation"])
    def list_experiments(limit: int = 30, strategy: str | None = None) -> ExperimentHistoryResponse:
        runs = tracker.list_runs(limit=limit, strategy=strategy)
        return ExperimentHistoryResponse(count=len(runs), runs=runs)

    return app


app = create_app()
