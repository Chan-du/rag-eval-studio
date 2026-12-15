"""Batch RAG benchmark runner comparing BM25, Dense Vector, and Hybrid RRF."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

from rag_eval_studio.config import settings
from rag_eval_studio.evaluation.metrics import (
    answer_relevance_score,
    citation_precision_score,
    faithfulness_score,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from rag_eval_studio.models import (
    EvalSample,
    RetrievalStrategy,
    SampleEvalResult,
    StrategyBenchmarkResult,
)
from rag_eval_studio.pipeline import RAGPipeline


def load_eval_dataset(path: Path | None = None) -> list[EvalSample]:
    """Load golden Q&A evaluation samples from JSON."""
    target = path or settings.eval_dataset_path
    raw = json.loads(target.read_text(encoding="utf-8"))
    return [EvalSample.model_validate(item) for item in raw]


class BenchmarkRunner:
    """Evaluates retrieval and grounded generation across retrieval strategies."""

    def __init__(self, pipeline: RAGPipeline) -> None:
        self.pipeline = pipeline

    def evaluate_strategy(
        self,
        samples: list[EvalSample],
        strategy: RetrievalStrategy = "hybrid",
        top_k: int = 4,
        alpha: float | None = None,
        rrf_k: int | None = None,
    ) -> StrategyBenchmarkResult:
        """Run all evaluation samples against a single retrieval strategy."""
        results: list[SampleEvalResult] = []
        for sample in samples:
            response = self.pipeline.query(
                query=sample.question,
                strategy=strategy,
                top_k=top_k,
                alpha=alpha,
                rrf_k=rrf_k,
            )
            retrieved_docs = [rc.chunk.doc_id for rc in response.retrieved_chunks]
            results.append(
                SampleEvalResult(
                    sample_id=sample.sample_id,
                    question=sample.question,
                    category=sample.category,
                    retrieved_doc_ids=retrieved_docs,
                    relevant_doc_ids=sample.relevant_doc_ids,
                    recall_at_k=recall_at_k(retrieved_docs, sample.relevant_doc_ids),
                    precision_at_k=precision_at_k(retrieved_docs, sample.relevant_doc_ids),
                    mrr=mean_reciprocal_rank(retrieved_docs, sample.relevant_doc_ids),
                    ndcg_at_k=ndcg_at_k(retrieved_docs, sample.relevant_doc_ids),
                    faithfulness=faithfulness_score(response.answer, response.retrieved_chunks),
                    answer_relevance=answer_relevance_score(
                        response.answer, sample.reference_answer
                    ),
                    citation_precision=citation_precision_score(
                        response.answer, len(response.retrieved_chunks)
                    ),
                    latency_ms=response.total_latency_ms,
                    generated_answer=response.answer,
                )
            )

        return StrategyBenchmarkResult(
            strategy=strategy,
            top_k=top_k,
            num_samples=len(results),
            avg_recall_at_k=round(mean(r.recall_at_k for r in results), 4) if results else 0.0,
            avg_precision_at_k=round(mean(r.precision_at_k for r in results), 4) if results else 0.0,
            avg_mrr=round(mean(r.mrr for r in results), 4) if results else 0.0,
            avg_ndcg_at_k=round(mean(r.ndcg_at_k for r in results), 4) if results else 0.0,
            avg_faithfulness=round(mean(r.faithfulness for r in results), 4) if results else 0.0,
            avg_answer_relevance=round(mean(r.answer_relevance for r in results), 4)
            if results
            else 0.0,
            avg_citation_precision=round(mean(r.citation_precision for r in results), 4)
            if results
            else 0.0,
            avg_latency_ms=round(mean(r.latency_ms for r in results), 2) if results else 0.0,
            samples=results,
        )

    def compare_strategies(
        self,
        samples: list[EvalSample],
        strategies: list[RetrievalStrategy] | None = None,
        top_k: int = 4,
        alpha: float | None = None,
    ) -> list[StrategyBenchmarkResult]:
        """Benchmark multiple retrieval strategies side-by-side."""
        targets: list[RetrievalStrategy] = strategies or ["bm25", "vector", "hybrid"]
        return [
            self.evaluate_strategy(samples=samples, strategy=s, top_k=top_k, alpha=alpha)
            for s in targets
        ]


def format_markdown_report(results: list[StrategyBenchmarkResult]) -> str:
    """Render strategy benchmark results as a GitHub-flavored Markdown table."""
    lines = [
        "| Strategy | Top-K | Recall@K | Precision@K | MRR | NDCG@K | Faithfulness | Answer Rel. | Citation Prec. | Avg Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r.strategy}` | {r.top_k} | {r.avg_recall_at_k:.3f} | "
            f"{r.avg_precision_at_k:.3f} | {r.avg_mrr:.3f} | {r.avg_ndcg_at_k:.3f} | "
            f"{r.avg_faithfulness:.3f} | {r.avg_answer_relevance:.3f} | "
            f"{r.avg_citation_precision:.3f} | {r.avg_latency_ms:.2f} |"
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
