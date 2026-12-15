"""Retrieval & generation evaluation metrics and benchmark runner."""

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

__all__ = [
    "BenchmarkRunner",
    "answer_relevance_score",
    "citation_precision_score",
    "faithfulness_score",
    "load_eval_dataset",
    "mean_reciprocal_rank",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
]
