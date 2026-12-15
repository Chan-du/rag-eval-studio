"""Example: Evaluate your own custom documents with synthetic evals & a CI quality gate."""

import sys

from rag_eval_studio.evaluation import (
    BenchmarkRunner,
    SyntheticEvalGenerator,
    check_quality_gates,
)
from rag_eval_studio.models import Document
from rag_eval_studio.pipeline import RAGPipeline


def main() -> None:
    custom_docs = [
        Document(
            doc_id="incident_runbook",
            title="Database Failover Runbook",
            content=(
                "# Database Failover Runbook\n\n"
                "## Automatic Replica Promotion\n"
                "When the primary PostgreSQL node misses three consecutive health checks over 15 seconds, "
                "Patroni promotes the most up-to-date synchronous standby replica automatically.\n\n"
                "## Connection Pool Draining\n"
                "PgBouncer pauses active client pools during cutover so in-flight transactions finish "
                "gracefully before routing traffic to the new leader."
            ),
            metadata={"category": "sre"},
        ),
        Document(
            doc_id="sla_policy",
            title="API Latency SLA Policy",
            content=(
                "# API Latency SLA Policy\n\n"
                "## Tier-1 Service Objectives\n"
                "All Tier-1 inference endpoints must maintain 99.95 percent availability and keep "
                "P95 Time To First Token below 400 milliseconds across regional clusters."
            ),
            metadata={"category": "sre"},
        ),
    ]

    pipeline = RAGPipeline()
    pipeline.ingest_documents(custom_docs, replace=True)

    # Bootstrap a golden eval dataset automatically from the custom docs
    samples = SyntheticEvalGenerator().generate(pipeline.chunks, max_samples=4)
    print(f"Bootstrapped {len(samples)} synthetic golden Q&A samples.")

    # Enforce quality thresholds just like in CI/CD
    runner = BenchmarkRunner(pipeline)
    result = runner.evaluate_strategy(samples=samples, strategy="hybrid_rerank", top_k=3)
    passed, failures = check_quality_gates(
        result,
        min_recall=0.80,
        min_mrr=0.80,
        min_faithfulness=0.85,
        min_abstention=0.80,
    )
    print(
        f"Recall@3={result.avg_recall_at_k:.3f} | MRR={result.avg_mrr:.3f} | "
        f"Faithfulness={result.avg_faithfulness:.3f} | Abstention={result.abstention_accuracy}"
    )
    if not passed:
        print("Quality gate failed:", failures)
        sys.exit(1)
    print("Quality gate PASSED!")


if __name__ == "__main__":
    main()
