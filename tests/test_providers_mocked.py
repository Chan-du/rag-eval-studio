"""Mocked HTTP tests verifying OpenAI, Gemini, Ollama, Cohere, and LLM-as-a-Judge integrations."""

from __future__ import annotations

from typing import Any

import httpx
import numpy as np
import pytest

from rag_eval_studio.config import Settings
from rag_eval_studio.evaluation.judge import LLMJudge
from rag_eval_studio.generation.llm import (
    GeminiProvider,
    OllamaProvider,
    OpenAIProvider,
    build_llm_provider,
)
from rag_eval_studio.models import Chunk, RetrievedChunk
from rag_eval_studio.retrieval.embeddings import (
    GeminiEmbedder,
    OllamaEmbedder,
    OpenAIEmbedder,
    build_embedder,
)
from rag_eval_studio.retrieval.reranker import CohereReranker, build_reranker


class _DummyResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._payload


def _sample_retrieved() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="c1",
                doc_id="rag_architecture",
                title="Hybrid RAG",
                section="RRF",
                text="Reciprocal Rank Fusion uses k=60 to merge BM25 and dense vector rankings.",
                chunk_index=0,
            ),
            score=0.9,
            rank=1,
            retriever="hybrid",
        )
    ]


def test_openai_gemini_ollama_llm_providers_and_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_post(url: str, **_kwargs: Any) -> _DummyResponse:
        if "openai.com" in url:
            return _DummyResponse(
                {
                    "choices": [{"message": {"content": "RRF merges BM25 and dense search with k=60 [1]."}}],
                    "usage": {"prompt_tokens": 42, "completion_tokens": 12},
                }
            )
        if "generativelanguage.googleapis.com" in url:
            return _DummyResponse(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": '{"faithfulness": 5, "context_relevance": 5, "answer_correctness": 4, "reasoning": "Grounded."}'
                                    }
                                ]
                            }
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 15},
                }
            )
        return _DummyResponse(
            {"message": {"content": "Insufficient context in the knowledge base to answer this question."}}
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    chunks = _sample_retrieved()

    openai_llm = OpenAIProvider(api_key="sk-test", model="gpt-4o-mini")
    res_oai = openai_llm.generate("How does RRF work?", chunks)
    assert res_oai.provider == "openai"
    assert res_oai.abstained is False
    assert len(res_oai.citations) == 1
    assert res_oai.prompt_tokens == 42

    gemini_llm = GeminiProvider(api_key="gem-test", model="gemini-2.5-flash")
    judge = LLMJudge(gemini_llm)
    score = judge.score("How does RRF work?", res_oai.answer, "RRF merges rankings.", chunks)
    assert score is not None
    assert score.faithfulness == 1.0
    assert score.answer_correctness == 0.75

    ollama_llm = OllamaProvider(base_url="http://localhost:11434", model="llama3.2")
    res_ol = ollama_llm.generate("Unrelated?", chunks)
    assert res_ol.abstained is True
    assert res_ol.citations == []

    # Verify factory routing
    assert isinstance(build_llm_provider(Settings(llm_provider="openai", openai_api_key="k")), OpenAIProvider)
    assert isinstance(build_llm_provider(Settings(llm_provider="gemini", gemini_api_key="k")), GeminiProvider)
    assert isinstance(build_llm_provider(Settings(llm_provider="ollama")), OllamaProvider)


def test_openai_gemini_ollama_embedders_and_cohere_reranker(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_post(url: str, **kwargs: Any) -> _DummyResponse:
        if "openai.com/v1/embeddings" in url:
            inputs = kwargs["json"]["input"]
            return _DummyResponse(
                {"data": [{"index": i, "embedding": [1.0, float(i + 1)]} for i in range(len(inputs))]}
            )
        if "batchEmbedContents" in url:
            reqs = kwargs["json"]["requests"]
            return _DummyResponse({"embeddings": [{"values": [0.5, 0.5]} for _ in reqs]})
        if "embedContent" in url:
            return _DummyResponse({"embedding": {"values": [0.5, 0.5]}})
        if "/api/embed" in url:
            inputs = kwargs["json"]["input"]
            return _DummyResponse({"embeddings": [[0.2, 0.8] for _ in inputs]})
        if "api.cohere.com/v2/rerank" in url:
            return _DummyResponse({"results": [{"index": 0, "relevance_score": 0.987}]})
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(httpx, "post", fake_post)

    oai_emb = OpenAIEmbedder(api_key="sk-test")
    mat = oai_emb.embed_documents(["doc a", "doc b"])
    assert mat.shape == (2, 2)
    assert np.isclose(np.linalg.norm(mat[0]), 1.0)
    assert oai_emb.embed_query("query").shape == (2,)

    gem_emb = GeminiEmbedder(api_key="gem-test")
    assert gem_emb.embed_documents(["doc a"]).shape == (1, 2)
    assert gem_emb.embed_query("query").shape == (2,)

    ol_emb = OllamaEmbedder()
    assert ol_emb.embed_documents(["doc a", "doc b"]).shape == (2, 2)
    assert ol_emb.embed_query("query").shape == (2,)

    reranker = CohereReranker(api_key="co-test")
    reranked = reranker.rerank("How does RRF work?", _sample_retrieved(), top_k=1)
    assert len(reranked) == 1
    assert reranked[0].score == 0.987
    assert reranked[0].retriever == "hybrid_rerank"

    assert isinstance(build_embedder(Settings(embedding_provider="openai", openai_api_key="k")), OpenAIEmbedder)
    assert isinstance(build_embedder(Settings(embedding_provider="gemini", gemini_api_key="k")), GeminiEmbedder)
    assert isinstance(build_embedder(Settings(embedding_provider="ollama")), OllamaEmbedder)
    assert isinstance(build_reranker(Settings(cohere_api_key="k")), CohereReranker)
