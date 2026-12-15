"""Batch RAG benchmark runner, hyperparameter grid sweep, regression diff, and CI quality gates."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

import numpy as np

from rag_eval_studio.config import settings
from rag_eval_studio.evaluation.judge import LLMJudge
from rag_eval_studio.evaluation.metrics import (
    answer_relevance_score,
    citation_attribution_score,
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
from rag_eval_studio.models import (
    ChunkingStrategy,
    EvalSample,
    MetricDelta,
    QueryTransformMode,
    RegressionReport,
    RetrievalStrategy,
    SampleEvalResult,
    StrategyBenchmarkResult,
    SweepPoint,
)
from rag_eval_studio.pipeline import RAGPipeline
from rag_eval_studio.tracking import ExperimentTracker


def load_eval_dataset(path: Path | None = None) -> list[EvalSample]:
    """Load golden Q&A evaluation samples from JSON."""
    target = path or settings.eval_dataset_path
    raw = json.loads(target.read_text(encoding="utf-8"))
    return [EvalSample.model_validate(item) for item in raw]


def save_benchmark_results(results: list[StrategyBenchmarkResult], path: Path) -> Path:
    """Persist benchmark results as JSON for baseline regression comparisons."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([r.model_dump() for r in results], indent=2),
        encoding="utf-8",
    )
    return path


def load_benchmark_results(path: Path) -> list[StrategyBenchmarkResult]:
    """Load previously saved benchmark results from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [StrategyBenchmarkResult.model_validate(item) for item in raw]


class BenchmarkRunner:
    """Evaluates retrieval, reranking, grounded generation, sweeps, and regressions."""

    def __init__(
        self,
        pipeline: RAGPipeline,
        tracker: ExperimentTracker | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.tracker = tracker

    def evaluate_strategy(
        self,
        samples: list[EvalSample],
        strategy: RetrievalStrategy = "hybrid_rerank",
        top_k: int = 4,
        alpha: float | None = None,
        rrf_k: int | None = None,
        query_transform: QueryTransformMode = "none",
        use_llm_judge: bool = False,
    ) -> StrategyBenchmarkResult:
        """Run all evaluation samples against a single retrieval strategy (bypassing cache)."""
        judge = LLMJudge(self.pipeline.llm) if use_llm_judge else None
        results: list[SampleEvalResult] = []

        for sample in samples:
            response = self.pipeline.query(
                query=sample.question,
                strategy=strategy,
                top_k=top_k,
                alpha=alpha,
                rrf_k=rrf_k,
                query_transform=query_transform,
                use_cache=False,
            )
            retrieved_docs = [rc.chunk.doc_id for rc in response.retrieved_chunks]

            if sample.unanswerable:
                hit = 0.0
                rec = 0.0
                prec = 0.0
                mrr = 0.0
                ndcg = 0.0
                faith = (
                    1.0
                    if response.abstained
                    else faithfulness_score(response.answer, response.retrieved_chunks)
                )
                attr = (
                    1.0
                    if response.abstained
                    else citation_attribution_score(response.answer, response.retrieved_chunks)
                )
                ans_rel = 1.0 if response.abstained else 0.0
                rl = 1.0 if response.abstained else 0.0
                cite_prec = (
                    1.0
                    if response.abstained
                    else citation_precision_score(response.answer, len(response.retrieved_chunks))
                )
                abstention_ok: float | None = 1.0 if response.abstained else 0.0
            else:
                hit = hit_rate_at_k(retrieved_docs, sample.relevant_doc_ids)
                rec = recall_at_k(retrieved_docs, sample.relevant_doc_ids)
                prec = precision_at_k(retrieved_docs, sample.relevant_doc_ids)
                mrr = mean_reciprocal_rank(retrieved_docs, sample.relevant_doc_ids)
                ndcg = ndcg_at_k(retrieved_docs, sample.relevant_doc_ids)
                faith = faithfulness_score(response.answer, response.retrieved_chunks)
                attr = citation_attribution_score(response.answer, response.retrieved_chunks)
                ans_rel = answer_relevance_score(response.answer, sample.reference_answer)
                rl = rouge_l_score(response.answer, sample.reference_answer)
                cite_prec = citation_precision_score(
                    response.answer, len(response.retrieved_chunks)
                )
                abstention_ok = None

            failure_mode = diagnose_failure_mode(
                unanswerable=sample.unanswerable,
                abstained=response.abstained,
                recall=rec,
                faithfulness=faith,
            )
            judge_score = (
                judge.score(
                    question=sample.question,
                    answer=response.answer,
                    reference_answer=sample.reference_answer,
                    retrieved_chunks=response.retrieved_chunks,
                )
                if judge is not None
                else None
            )

            results.append(
                SampleEvalResult(
                    sample_id=sample.sample_id,
                    question=sample.question,
                    category=sample.category,
                    unanswerable=sample.unanswerable,
                    abstained=response.abstained,
                    retrieved_doc_ids=retrieved_docs,
                    relevant_doc_ids=sample.relevant_doc_ids,
                    hit_at_k=hit,
                    recall_at_k=rec,
                    precision_at_k=prec,
                    mrr=mrr,
                    ndcg_at_k=ndcg,
                    faithfulness=faith,
                    citation_attribution=attr,
                    answer_relevance=ans_rel,
                    rouge_l=rl,
                    citation_precision=cite_prec,
                    abstention_correct=abstention_ok,
                    failure_mode=failure_mode,
                    latency_ms=response.total_latency_ms,
                    generated_answer=response.answer,
                    judge_score=judge_score,
                )
            )

        answerable = [r for r in results if not r.unanswerable]
        unanswerable = [r for r in results if r.unanswerable]
        latencies = [r.latency_ms for r in results]

        return StrategyBenchmarkResult(
            strategy=strategy,
            chunking_strategy=self.pipeline.chunking_strategy,
            query_transform=query_transform,
            top_k=top_k,
            alpha=self.pipeline.hybrid.alpha if alpha is None else alpha,
            chunk_size=self.pipeline.chunk_size,
            num_samples=len(results),
            avg_hit_at_k=round(mean(r.hit_at_k for r in answerable), 4) if answerable else 0.0,
            avg_recall_at_k=round(mean(r.recall_at_k for r in answerable), 4) if answerable else 0.0,
            avg_precision_at_k=round(mean(r.precision_at_k for r in answerable), 4)
            if answerable
            else 0.0,
            avg_mrr=round(mean(r.mrr for r in answerable), 4) if answerable else 0.0,
            avg_ndcg_at_k=round(mean(r.ndcg_at_k for r in answerable), 4) if answerable else 0.0,
            avg_faithfulness=round(mean(r.faithfulness for r in answerable), 4)
            if answerable
            else 0.0,
            avg_citation_attribution=round(mean(r.citation_attribution for r in answerable), 4)
            if answerable
            else 0.0,
            avg_answer_relevance=round(mean(r.answer_relevance for r in answerable), 4)
            if answerable
            else 0.0,
            avg_rouge_l=round(mean(r.rouge_l for r in answerable), 4) if answerable else 0.0,
            avg_citation_precision=round(mean(r.citation_precision for r in answerable), 4)
            if answerable
            else 0.0,
            abstention_accuracy=round(
                mean(r.abstention_correct for r in unanswerable if r.abstention_correct is not None),
                4,
            )
            if unanswerable
            else None,
            avg_latency_ms=round(mean(latencies), 2) if latencies else 0.0,
            p95_latency_ms=round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
            samples=results,
        )

    def compare_strategies(
        self,
        samples: list[EvalSample],
        strategies: list[RetrievalStrategy] | None = None,
        top_k: int = 4,
        alpha: float | None = None,
        query_transform: QueryTransformMode = "none",
        use_llm_judge: bool = False,
        log_run: bool = False,
        tag: str = "",
    ) -> list[StrategyBenchmarkResult]:
        """Benchmark multiple retrieval strategies side-by-side and optionally log to SQLite."""
        targets: list[RetrievalStrategy] = strategies or [
            "bm25",
            "vector",
            "hybrid",
            "hybrid_rerank",
        ]
        results = [
            self.evaluate_strategy(
                samples=samples,
                strategy=s,
                top_k=top_k,
                alpha=alpha,
                query_transform=query_transform,
                use_llm_judge=use_llm_judge,
            )
            for s in targets
        ]
        if log_run and self.tracker is not None:
            self.tracker.log_results(results, tag=tag)
        return results

    def run_hyperparameter_sweep(
        self,
        samples: list[EvalSample],
        chunk_sizes: list[int] | None = None,
        alphas: list[float] | None = None,
        top_ks: list[int] | None = None,
        chunking_strategies: list[ChunkingStrategy] | None = None,
        strategy: RetrievalStrategy = "hybrid_rerank",
        overlap_ratio: float = 0.18,
    ) -> list[SweepPoint]:
        """Grid search over chunking_strategy, chunk_size, hybrid alpha, and top_k."""
        sizes = chunk_sizes or [300, 450, 650]
        alpha_grid = alphas or [0.25, 0.5, 0.75]
        k_grid = top_ks or [3, 5]
        chunkers: list[ChunkingStrategy] = chunking_strategies or [self.pipeline.chunking_strategy]

        orig_chunk_size = self.pipeline.chunk_size
        orig_chunk_overlap = self.pipeline.chunk_overlap
        orig_chunking = self.pipeline.chunking_strategy
        points: list[SweepPoint] = []

        try:
            for c_strat in chunkers:
                for c_size in sizes:
                    c_overlap = max(20, min(c_size - 20, int(c_size * overlap_ratio)))
                    self.pipeline.rechunk(
                        chunk_size=c_size,
                        chunk_overlap=c_overlap,
                        chunking_strategy=c_strat,
                    )
                    for k in k_grid:
                        for alpha in alpha_grid:
                            res = self.evaluate_strategy(
                                samples=samples,
                                strategy=strategy,
                                top_k=k,
                                alpha=alpha,
                            )
                            composite = round(
                                0.35 * res.avg_recall_at_k
                                + 0.25 * res.avg_mrr
                                + 0.25 * res.avg_ndcg_at_k
                                + 0.15 * res.avg_faithfulness,
                                4,
                            )
                            points.append(
                                SweepPoint(
                                    strategy=strategy,
                                    chunking_strategy=c_strat,
                                    chunk_size=c_size,
                                    chunk_overlap=c_overlap,
                                    top_k=k,
                                    alpha=alpha,
                                    avg_recall_at_k=res.avg_recall_at_k,
                                    avg_mrr=res.avg_mrr,
                                    avg_ndcg_at_k=res.avg_ndcg_at_k,
                                    avg_faithfulness=res.avg_faithfulness,
                                    avg_answer_relevance=res.avg_answer_relevance,
                                    avg_latency_ms=res.avg_latency_ms,
                                    composite_score=composite,
                                )
                            )
        finally:
            self.pipeline.rechunk(
                chunk_size=orig_chunk_size,
                chunk_overlap=orig_chunk_overlap,
                chunking_strategy=orig_chunking,
            )

        points.sort(key=lambda p: (p.composite_score, -p.avg_latency_ms), reverse=True)
        return points


def check_quality_gates(
    result: StrategyBenchmarkResult,
    min_recall: float = 0.80,
    min_mrr: float = 0.75,
    min_ndcg: float = 0.75,
    min_faithfulness: float = 0.85,
    min_abstention: float | None = 0.80,
) -> tuple[bool, list[str]]:
    """Evaluate a benchmark result against CI/CD quality thresholds."""
    failures: list[str] = []
    if result.avg_recall_at_k < min_recall:
        failures.append(
            f"Recall@{result.top_k} {result.avg_recall_at_k:.3f} < threshold {min_recall:.3f}"
        )
    if result.avg_mrr < min_mrr:
        failures.append(f"MRR {result.avg_mrr:.3f} < threshold {min_mrr:.3f}")
    if result.avg_ndcg_at_k < min_ndcg:
        failures.append(
            f"NDCG@{result.top_k} {result.avg_ndcg_at_k:.3f} < threshold {min_ndcg:.3f}"
        )
    if result.avg_faithfulness < min_faithfulness:
        failures.append(
            f"Faithfulness {result.avg_faithfulness:.3f} < threshold {min_faithfulness:.3f}"
        )
    if (
        min_abstention is not None
        and result.abstention_accuracy is not None
        and result.abstention_accuracy < min_abstention
    ):
        failures.append(
            f"Abstention Accuracy {result.abstention_accuracy:.3f} < threshold {min_abstention:.3f}"
        )
    return len(failures) == 0, failures


def compare_to_baseline(
    baseline_results: list[StrategyBenchmarkResult],
    candidate_results: list[StrategyBenchmarkResult],
    tolerance: float = 0.02,
) -> RegressionReport:
    """Compare candidate benchmark results against a saved baseline and detect regressions."""
    baseline_map = {r.strategy: r for r in baseline_results}
    deltas: list[MetricDelta] = []
    regressed_samples: list[dict[str, object]] = []
    improved_samples: list[dict[str, object]] = []
    tracked_metrics = [
        ("avg_recall_at_k", "Recall@K"),
        ("avg_mrr", "MRR"),
        ("avg_ndcg_at_k", "NDCG@K"),
        ("avg_faithfulness", "Faithfulness"),
        ("avg_citation_attribution", "Cite Attribution"),
        ("avg_rouge_l", "ROUGE-L"),
    ]

    for cand in candidate_results:
        base = baseline_map.get(cand.strategy)
        if base is None:
            continue
        for attr, label in tracked_metrics:
            b_val = float(getattr(base, attr))
            c_val = float(getattr(cand, attr))
            diff = round(c_val - b_val, 4)
            regressed = diff < -tolerance
            deltas.append(
                MetricDelta(
                    strategy=cand.strategy,
                    metric=label,
                    baseline=b_val,
                    candidate=c_val,
                    delta=diff,
                    regressed=regressed,
                )
            )

        base_samples = {s.sample_id: s for s in base.samples}
        for s_cand in cand.samples:
            s_base = base_samples.get(s_cand.sample_id)
            if s_base is None or s_cand.unanswerable:
                continue
            r_diff = round(s_cand.recall_at_k - s_base.recall_at_k, 4)
            if r_diff < -0.05:
                regressed_samples.append(
                    {
                        "strategy": cand.strategy,
                        "sample_id": s_cand.sample_id,
                        "question": s_cand.question,
                        "baseline_recall": s_base.recall_at_k,
                        "candidate_recall": s_cand.recall_at_k,
                    }
                )
            elif r_diff > 0.05:
                improved_samples.append(
                    {
                        "strategy": cand.strategy,
                        "sample_id": s_cand.sample_id,
                        "question": s_cand.question,
                        "baseline_recall": s_base.recall_at_k,
                        "candidate_recall": s_cand.recall_at_k,
                    }
                )

    passed = not any(d.regressed for d in deltas)
    return RegressionReport(
        passed=passed,
        tolerance=tolerance,
        deltas=deltas,
        regressed_samples=regressed_samples,
        improved_samples=improved_samples,
    )


def format_markdown_report(results: list[StrategyBenchmarkResult]) -> str:
    """Render strategy benchmark results as a GitHub-flavored Markdown table."""
    lines = [
        "| Strategy | Top-K | Hit@K | Recall@K | Prec@K | MRR | NDCG@K | Faithfulness | Cite Attr. | ROUGE-L | Abstention | Avg / P95 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        abst = f"{r.abstention_accuracy:.3f}" if r.abstention_accuracy is not None else "n/a"
        lines.append(
            f"| `{r.strategy}` | {r.top_k} | {r.avg_hit_at_k:.3f} | {r.avg_recall_at_k:.3f} | "
            f"{r.avg_precision_at_k:.3f} | {r.avg_mrr:.3f} | {r.avg_ndcg_at_k:.3f} | "
            f"{r.avg_faithfulness:.3f} | {r.avg_citation_attribution:.3f} | "
            f"{r.avg_rouge_l:.3f} | {abst} | {r.avg_latency_ms:.2f} / {r.p95_latency_ms:.2f} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    pipeline = RAGPipeline()
    chunk_count = pipeline.load_corpus()
    samples = load_eval_dataset()
    runner = BenchmarkRunner(pipeline)
    comparison = runner.compare_strategies(samples=samples, top_k=4)
    print(f"Indexed {len(pipeline.documents)} documents into {chunk_count} chunks.")
    print(f"Evaluated {len(samples)} golden Q&A samples:\n")
    print(format_markdown_report(comparison))
