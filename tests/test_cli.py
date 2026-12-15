"""CLI tests for the `rag-eval` Typer command suite."""

from pathlib import Path

from typer.testing import CliRunner

from rag_eval_studio.cli import app

runner = CliRunner()


def test_cli_ingest_query_benchmark_gate_diff_and_synth(tmp_path: Path) -> None:
    index_dir = tmp_path / "idx"
    bench_a = tmp_path / "bench_a.json"
    bench_b = tmp_path / "bench_b.json"
    md_path = tmp_path / "bench.md"
    synth_path = tmp_path / "synth.json"

    res_ingest = runner.invoke(app, ["ingest", "--index-dir", str(index_dir)])
    assert res_ingest.exit_code == 0, res_ingest.stdout
    assert (index_dir / "documents.json").exists()

    res_query = runner.invoke(
        app,
        ["query", "How does PagedAttention work?", "--index-dir", str(index_dir), "--strategy", "hybrid_rerank"],
    )
    assert res_query.exit_code == 0, res_query.stdout
    assert "PagedAttention" in res_query.stdout

    res_bench = runner.invoke(
        app,
        [
            "benchmark",
            "--index-dir",
            str(index_dir),
            "--strategies",
            "bm25,hybrid_rerank",
            "--output",
            str(bench_a),
            "--markdown",
            str(md_path),
        ],
    )
    assert res_bench.exit_code == 0, res_bench.stdout
    assert bench_a.exists() and md_path.exists()

    bench_b.write_text(bench_a.read_text(encoding="utf-8"), encoding="utf-8")
    res_diff = runner.invoke(app, ["diff", str(bench_a), str(bench_b)])
    assert res_diff.exit_code == 0, res_diff.stdout

    res_gate = runner.invoke(
        app,
        ["gate", "--strategy", "hybrid_rerank", "--min-recall", "0.85", "--min-mrr", "0.85"],
    )
    assert res_gate.exit_code == 0, res_gate.stdout

    res_synth = runner.invoke(
        app,
        ["generate-eval", "--output", str(synth_path), "--max-samples", "5"],
    )
    assert res_synth.exit_code == 0, res_synth.stdout
    assert synth_path.exists()
