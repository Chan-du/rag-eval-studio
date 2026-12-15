"""Unit tests for IR/generation metrics, quality gates, regression diffs, sweeps, and synth eval."""

from pathlib import Path

from rag_eval_studio.evaluation.metrics import (
    answer_relevance_score,
    citation_precision_score,
    diagnose_failure_mode,
    faithfulness_score,
    hit_rate_at_k,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    rouge_l_score,
)
from rag_eval_studio.evaluation.runner import (
    BenchmarkRunner,
    check_quality_gates,
    compare_to_baseline,
    load_benchmark_results,
    load_eval_dataset,
    save_benchmark_results,
)
from rag_eval_studio.evaluation.synth import SyntheticEvalGenerator
from rag_eval_studio.models import Chunk, RetrievedChunk
from rag_eval_studio.pipeline import RAGPipeline


def test_ir_metrics_exact_calculations() -> None:
    retrieved = ["doc_b", "doc_a", "doc_c"]
    relevant = ["doc_a", "doc_d"]

    assert hit_rate_at_k(retrieved, relevant) == 1.0
    assert recall_at_k(retrieved, relevant) == 0.5
    assert precision_at_k(retrieved, relevant) == round(1 / 3, 4)
    assert mean_reciprocal_rank(retrieved, relevant) == 0.5
    assert 0.0 < ndcg_at_k(retrieved, relevant) < 1.0


def test_generation_metrics_and_failure_diagnosis() -> None:
    chunk = Chunk(
        chunk_id="c1",
        doc_id="d1",
        title="RRF",
        section="Fusion",
        text="Reciprocal Rank Fusion merges BM25 and dense vector rankings using k=60.",
        chunk_index=0,
    )
    retrieved = [RetrievedChunk(chunk=chunk, score=0.9, rank=1, retriever="hybrid_rerank")]

    grounded_answer = "Reciprocal Rank Fusion merges BM25 and dense vector rankings [1]."
    hallucinated_answer = "Quantum teleportation accelerates submarine sonar arrays [3]."

    assert faithfulness_score(grounded_answer, retrieved) >= 0.9
    assert faithfulness_score(hallucinated_answer, retrieved) == 0.0
    assert citation_precision_score(grounded_answer, num_chunks=1) == 1.0
    assert citation_precision_score(hallucinated_answer, num_chunks=1) == 0.0
    assert answer_relevance_score(grounded_answer, chunk.text) > 0.7
    assert rouge_l_score(grounded_answer, chunk.text) > 0.7

    assert diagnose_failure_mode(True, True, 0.0, 1.0) == "ok"
    assert diagnose_failure_mode(True, False, 0.0, 0.5) == "hallucinated_unanswerable"
    assert diagnose_failure_mode(False, True, 0.0, 0.0) == "false_abstention"
    assert diagnose_failure_mode(False, False, 0.0, 0.9) == "retrieval_miss"
    assert diagnose_failure_mode(False, False, 0.5, 0.9) == "partial_recall"


def test_benchmark_gates_and_regression_diff(tmp_path: Path) -> None:
    pipeline = RAGPipeline()
    pipeline.load_corpus()
    samples = load_eval_dataset()

    runner = BenchmarkRunner(pipeline)
    results = runner.compare_strategies(samples=samples, top_k=4)

    assert len(results) == 4
    by_strategy = {r.strategy: r for r in results}
    hr = by_strategy["hybrid_rerank"]
    assert hr.avg_recall_at_k >= 0.90
    assert hr.avg_faithfulness >= 0.90
    assert hr.abstention_accuracy == 1.0

    passed, failures = check_quality_gates(hr, min_recall=0.85, min_mrr=0.85, min_abstention=0.80)
    assert passed and not failures

    failed_gate, gate_errs = check_quality_gates(hr, min_recall=1.01)
    assert not failed_gate and len(gate_errs) == 1

    report_path = save_benchmark_results(results, tmp_path / "baseline.json")
    loaded = load_benchmark_results(report_path)
    diff_report = compare_to_baseline(loaded, results, tolerance=0.01)
    assert diff_report.passed is True


def test_hyperparameter_sweep_and_synthetic_eval_generator() -> None:
    pipeline = RAGPipeline()
    pipeline.load_corpus()
    samples = load_eval_dataset()[:6]

    runner = BenchmarkRunner(pipeline)
    points = runner.run_hyperparameter_sweep(
        samples=samples,
        chunk_sizes=[350, 500],
        alphas=[0.3, 0.6],
        top_ks=[3],
        strategy="hybrid_rerank",
    )
    assert len(points) == 4
    assert points[0].composite_score >= points[-1].composite_score

    gen = SyntheticEvalGenerator()
    synth = gen.generate(pipeline.chunks, max_samples=6, include_unanswerable=True)
    assert len(synth) == 6
    assert any(s.unanswerable for s in synth)
    assert all(s.relevant_doc_ids for s in synth if not s.unanswerable)
