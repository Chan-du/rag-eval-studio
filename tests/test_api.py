"""Integration tests for the FastAPI RAG Eval Studio endpoints (REST, SSE, batch, metrics & tracker)."""

from pathlib import Path

from fastapi.testclient import TestClient

from rag_eval_studio.api.main import create_app
from rag_eval_studio.config import Settings
from rag_eval_studio.pipeline import RAGPipeline


def test_api_end_to_end_flow(tmp_path: Path) -> None:
    cfg = Settings(
        index_dir=tmp_path / ".rag_index",
        tracker_db_path=tmp_path / "runs.db",
    )
    pipeline = RAGPipeline(cfg=cfg)
    app = create_app(pipeline=pipeline)

    with TestClient(app) as client:
        # 1. Health check + timing middleware
        health = client.get("/health")
        assert health.status_code == 200
        assert "x-process-time-ms" in health.headers
        health_body = health.json()
        assert health_body["status"] == "ok"
        assert health_body["documents_indexed"] >= 10
        assert health_body["reranker"] == "cross-signal-local"

        # 2. Query hybrid_rerank with metadata filter + PRF expansion
        query_res = client.post(
            "/query",
            json={
                "query": "How does Reciprocal Rank Fusion combine retrievers?",
                "strategy": "hybrid_rerank",
                "query_transform": "prf",
                "top_k": 3,
                "filters": {"category": "retrieval"},
            },
        )
        assert query_res.status_code == 200
        q_body = query_res.json()
        assert q_body["strategy"] == "hybrid_rerank"
        assert q_body["abstained"] is False
        assert len(q_body["citations"]) >= 1

        # 3. SSE streaming endpoint
        stream_res = client.post(
            "/query/stream",
            json={"query": "How does FlashAttention work?", "strategy": "hybrid_rerank"},
        )
        assert stream_res.status_code == 200
        assert "event: retrieval" in stream_res.text
        assert "event: token" in stream_res.text
        assert "event: done" in stream_res.text

        # 4. Batch query endpoint
        batch_res = client.post(
            "/query/batch",
            json={
                "queries": [
                    {"query": "What is Matryoshka Representation Learning?"},
                    {"query": "What is PagedAttention?"},
                ]
            },
        )
        assert batch_res.status_code == 200
        assert batch_res.json()["count"] == 2

        # 5. Live metrics & cache telemetry
        metrics_res = client.get("/metrics")
        assert metrics_res.status_code == 200
        assert metrics_res.json()["total_queries"] >= 4

        # 6. Upload a markdown file via multipart upload, save/load, delete
        upload_res = client.post(
            "/documents/upload",
            files={
                "file": (
                    "edge_inference.md",
                    b"# Edge Inference\n\nQuantized GGUF weights enable running 8B LLMs on laptops.",
                    "text/markdown",
                )
            },
            data={"category": "edge"},
        )
        assert upload_res.status_code == 200
        assert upload_res.json()["documents_indexed"] == health_body["documents_indexed"] + 1
        assert client.post("/index/save").status_code == 200
        assert client.post("/index/load").status_code == 200
        del_res = client.delete("/documents/edge_inference")
        assert del_res.status_code == 200

        # 7. Run evaluation endpoint with SQLite experiment logging
        eval_res = client.post(
            "/evaluate",
            json={
                "strategies": ["bm25", "hybrid_rerank"],
                "top_k": 4,
                "log_run": True,
                "tag": "api-test",
            },
        )
        assert eval_res.status_code == 200
        e_body = eval_res.json()
        assert e_body["num_samples"] == 28
        assert len(e_body["results"]) == 2

        # 8. Experiment history endpoint
        exp_res = client.get("/experiments")
        assert exp_res.status_code == 200
        assert exp_res.json()["count"] == 2

        # 9. Hyperparameter sweep endpoint
        sweep_res = client.post(
            "/sweep",
            json={
                "strategy": "hybrid_rerank",
                "chunking_strategies": ["section", "semantic"],
                "chunk_sizes": [400],
                "alphas": [0.5],
                "top_ks": [3],
            },
        )
        assert sweep_res.status_code == 200
        assert sweep_res.json()["num_configs"] == 2

        # 10. Generate synthetic eval dataset endpoint
        synth_res = client.post("/eval-dataset/generate", json={"max_samples": 6})
        assert synth_res.status_code == 200
        assert synth_res.json()["num_samples"] == 6
