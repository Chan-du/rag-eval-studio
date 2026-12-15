"""Unit tests for RAG evaluation metrics and benchmark runner."""

from rag_eval_studio.evaluation.metrics import (
    answer_relevance_score,
    citation_precision_score,
    faithfulness_score,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from rag_eval_studio.evaluation.runner import BenchmarkRunner, load_eval_dataset
from rag_eval_studio.models import Chunk, RetrievedChunk
from rag_eval_studio.pipeline import RAGPipeline


def test_ir_metrics_exact_calculations() -> None:
    retrieved = ["doc_b", "doc_a", "doc_c"]
    relevant = ["doc_a", "doc_d"]

    assert recall_at_k(retrieved, relevant) == 0.5
    assert precision_at_k(retrieved, relevant) == round(1 / 3, 4)
    assert mean_reciprocal_rank(retrieved, relevant) == 0.5
    assert 0.0 < ndcg_at_k(retrieved, relevant) < 1.0


def test_generation_metrics() -> None:
    chunk = Chunk(
        chunk_id="c1",
        doc_id="d1",
        title="RRF",
        section="Fusion",
        text="Reciprocal Rank Fusion merges BM25 and dense vector rankings using k=60.",
        chunk_index=0,
    )
    retrieved = [RetrievedChunk(chunk=chunk, score=0.9, rank=1, retriever="hybrid")]

    grounded_answer = "Reciprocal Rank Fusion merges BM25 and dense vector rankings [1]."
    hallucinated_answer = "Quantum teleportation accelerates submarine sonar arrays [3]."

    assert faithfulness_score(grounded_answer, retrieved) >= 0.9
    assert faithfulness_score(hallucinated_answer, retrieved) == 0.0
    assert citation_precision_score(grounded_answer, num_chunks=1) == 1.0
    assert citation_precision_score(hallucinated_answer, num_chunks=1) == 0.0
    assert answer_relevance_score(grounded_answer, chunk.text) > 0.7


def test_benchmark_runner_on_bundled_corpus() -> None:
    pipeline = RAGPipeline()
    pipeline.load_corpus()
    samples = load_eval_dataset()

    runner = BenchmarkRunner(pipeline)
    results = runner.compare_strategies(samples=samples, top_k=4)

    assert len(results) == 3
    by_strategy = {r.strategy: r for r in results}
    assert by_strategy["hybrid"].avg_recall_at_k >= 0.85
    assert by_strategy["hybrid"].avg_faithfulness >= 0.90
    assert by_strategy["hybrid"].avg_citation_precision == 1.0
