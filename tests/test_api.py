"""Integration tests for the FastAPI RAG Eval Studio endpoints."""

from fastapi.testclient import TestClient

from rag_eval_studio.api.main import create_app


def test_api_end_to_end_flow() -> None:
    app = create_app()
    with TestClient(app) as client:
        # 1. Health check
        health = client.get("/health")
        assert health.status_code == 200
        health_body = health.json()
        assert health_body["status"] == "ok"
        assert health_body["documents_indexed"] >= 6
        assert health_body["chunks_indexed"] >= 10

        # 2. Query hybrid RAG
        query_res = client.post(
            "/query",
            json={
                "query": "How does Reciprocal Rank Fusion combine retrievers?",
                "strategy": "hybrid",
                "top_k": 3,
            },
        )
        assert query_res.status_code == 200
        q_body = query_res.json()
        assert q_body["strategy"] == "hybrid"
        assert len(q_body["retrieved_chunks"]) == 3
        assert len(q_body["citations"]) >= 1
        assert "[1]" in q_body["answer"] or "[" in q_body["answer"]

        # 3. Ingest a new custom document
        ingest_res = client.post(
            "/documents/ingest",
            json={
                "doc_id": "custom_speculative_decoding",
                "title": "Speculative Decoding",
                "content": (
                    "# Speculative Decoding\n\n"
                    "Speculative decoding uses a small draft model to propose candidate tokens "
                    "that a larger target LLM verifies in parallel in a single forward pass."
                ),
            },
        )
        assert ingest_res.status_code == 200
        assert ingest_res.json()["documents_indexed"] == health_body["documents_indexed"] + 1

        # 4. Query newly ingested document
        custom_q = client.post(
            "/query",
            json={"query": "How does speculative decoding use a draft model?", "strategy": "hybrid"},
        )
        assert custom_q.status_code == 200
        assert "draft model" in custom_q.json()["answer"].lower()

        # 5. Run evaluation endpoint
        eval_res = client.post(
            "/evaluate",
            json={"strategies": ["bm25", "hybrid"], "top_k": 4},
        )
        assert eval_res.status_code == 200
        e_body = eval_res.json()
        assert e_body["num_samples"] == 12
        assert len(e_body["results"]) == 2
