"""Zero-dependency SQLite experiment tracker for logging and comparing RAG benchmark runs."""

from __future__ import annotations

import sqlite3
import subprocess
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from rag_eval_studio.models import ExperimentRunRecord, StrategyBenchmarkResult

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS experiment_runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    git_commit TEXT NOT NULL,
    strategy TEXT NOT NULL,
    chunking_strategy TEXT NOT NULL,
    query_transform TEXT NOT NULL,
    chunk_size INTEGER NOT NULL,
    top_k INTEGER NOT NULL,
    alpha REAL NOT NULL,
    num_samples INTEGER NOT NULL,
    avg_hit_at_k REAL NOT NULL,
    avg_recall_at_k REAL NOT NULL,
    avg_precision_at_k REAL NOT NULL,
    avg_mrr REAL NOT NULL,
    avg_ndcg_at_k REAL NOT NULL,
    avg_faithfulness REAL NOT NULL,
    avg_citation_attribution REAL NOT NULL,
    avg_rouge_l REAL NOT NULL,
    abstention_accuracy REAL,
    avg_latency_ms REAL NOT NULL,
    p95_latency_ms REAL NOT NULL,
    tag TEXT NOT NULL DEFAULT ''
);
"""


def _detect_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


class ExperimentTracker:
    """Persists RAG evaluation runs into a local SQLite database for historical trend tracking."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def log_results(
        self,
        results: list[StrategyBenchmarkResult],
        tag: str = "",
    ) -> list[ExperimentRunRecord]:
        """Persist one or more StrategyBenchmarkResults and return the saved records."""
        commit = _detect_git_commit()
        now = datetime.now(UTC).isoformat(timespec="seconds")
        records: list[ExperimentRunRecord] = []

        with self._connect() as conn:
            for r in results:
                rec = ExperimentRunRecord(
                    run_id=uuid.uuid4().hex[:10],
                    created_at=now,
                    git_commit=commit,
                    strategy=r.strategy,
                    chunking_strategy=r.chunking_strategy,
                    query_transform=r.query_transform,
                    chunk_size=r.chunk_size or 450,
                    top_k=r.top_k,
                    alpha=0.5 if r.alpha is None else r.alpha,
                    num_samples=r.num_samples,
                    avg_hit_at_k=r.avg_hit_at_k,
                    avg_recall_at_k=r.avg_recall_at_k,
                    avg_precision_at_k=r.avg_precision_at_k,
                    avg_mrr=r.avg_mrr,
                    avg_ndcg_at_k=r.avg_ndcg_at_k,
                    avg_faithfulness=r.avg_faithfulness,
                    avg_citation_attribution=r.avg_citation_attribution,
                    avg_rouge_l=r.avg_rouge_l,
                    abstention_accuracy=r.abstention_accuracy,
                    avg_latency_ms=r.avg_latency_ms,
                    p95_latency_ms=r.p95_latency_ms,
                    tag=tag,
                )
                conn.execute(
                    """
                    INSERT INTO experiment_runs VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        rec.run_id,
                        rec.created_at,
                        rec.git_commit,
                        rec.strategy,
                        rec.chunking_strategy,
                        rec.query_transform,
                        rec.chunk_size,
                        rec.top_k,
                        rec.alpha,
                        rec.num_samples,
                        rec.avg_hit_at_k,
                        rec.avg_recall_at_k,
                        rec.avg_precision_at_k,
                        rec.avg_mrr,
                        rec.avg_ndcg_at_k,
                        rec.avg_faithfulness,
                        rec.avg_citation_attribution,
                        rec.avg_rouge_l,
                        rec.abstention_accuracy,
                        rec.avg_latency_ms,
                        rec.p95_latency_ms,
                        rec.tag,
                    ),
                )
                records.append(rec)

        return records

    def list_runs(
        self,
        limit: int = 50,
        strategy: str | None = None,
    ) -> list[ExperimentRunRecord]:
        """Fetch recent logged benchmark runs ordered newest-first."""
        query = "SELECT * FROM experiment_runs"
        params: list[object] = []
        if strategy:
            query += " WHERE strategy = ?"
            params.append(strategy)
        query += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, params).fetchall()

        return [ExperimentRunRecord.model_validate(dict(row)) for row in rows]

    def clear(self) -> None:
        """Delete all logged experiment runs."""
        with self._connect() as conn:
            conn.execute("DELETE FROM experiment_runs")
