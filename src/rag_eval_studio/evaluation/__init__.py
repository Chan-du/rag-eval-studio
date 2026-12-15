"""Retrieval & generation evaluation metrics, LLM judge, sweeps, and synthetic dataset generation."""

from rag_eval_studio.evaluation.judge import LLMJudge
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
    format_markdown_report,
    load_benchmark_results,
    load_eval_dataset,
    save_benchmark_results,
)
from rag_eval_studio.evaluation.synth import SyntheticEvalGenerator

__all__ = [
    "BenchmarkRunner",
    "LLMJudge",
    "SyntheticEvalGenerator",
    "answer_relevance_score",
    "check_quality_gates",
    "citation_precision_score",
    "compare_to_baseline",
    "diagnose_failure_mode",
    "faithfulness_score",
    "format_markdown_report",
    "hit_rate_at_k",
    "load_benchmark_results",
    "load_eval_dataset",
    "mean_reciprocal_rank",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "rouge_l_score",
    "save_benchmark_results",
]
