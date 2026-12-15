"""CLI tests for the `rag-eval` Typer command suite."""

from pathlib import Path

from typer.testing import CliRunner

from rag_eval_studio.cli import app

runner = CliRunner()


def test_cli_full_workflow(tmp_path: Path) -> None:
    index_dir = tmp_path / "idx"
    tracker_db = tmp_path / "runs.db"
    bench_a = tmp_path / "bench_a.json"
    bench_b = tmp_path / "bench_b.json"
    md_path = tmp_path / "bench.md"
    html_path = tmp_path / "bench.html"
    report_path = tmp_path / "standalone.html"
    synth_path = tmp_path / "synth.json"
    sweep_path = tmp_path / "sweep.json"

    res_ingest = runner.invoke(
        app,
        ["ingest", "--index-dir", str(index_dir), "--chunking", "semantic"],
    )
    assert res_ingest.exit_code == 0, res_ingest.stdout
    assert (index_dir / "documents.json").exists()

    res_query = runner.invoke(
        app,
        [
            "query",
            "How does PagedAttention work?",
            "--index-dir",
            str(index_dir),
            "--strategy",
            "hybrid_rerank",
            "--transform",
            "prf",
        ],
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
            "--track",
            "--tag",
            "cli-test",
            "--tracker-db",
            str(tracker_db),
            "--output",
            str(bench_a),
            "--markdown",
            str(md_path),
            "--html",
            str(html_path),
        ],
    )
    assert res_bench.exit_code == 0, res_bench.stdout
    assert bench_a.exists() and md_path.exists() and html_path.exists()

    res_hist = runner.invoke(app, ["history", "--tracker-db", str(tracker_db)])
    assert res_hist.exit_code == 0, res_hist.stdout
    assert "Experiment History (2 runs)" in res_hist.stdout

    res_report = runner.invoke(app, ["report", "--output", str(report_path)])
    assert res_report.exit_code == 0, res_report.stdout
    assert report_path.exists()

    bench_b.write_text(bench_a.read_text(encoding="utf-8"), encoding="utf-8")
    res_diff = runner.invoke(app, ["diff", str(bench_a), str(bench_b)])
    assert res_diff.exit_code == 0, res_diff.stdout

    res_gate = runner.invoke(
        app,
        ["gate", "--strategy", "hybrid_rerank", "--min-recall", "0.85", "--min-mrr", "0.85"],
    )
    assert res_gate.exit_code == 0, res_gate.stdout

    res_sweep = runner.invoke(
        app,
        [
            "sweep",
            "--chunking-strategies",
            "section",
            "--chunk-sizes",
            "450",
            "--alphas",
            "0.5",
            "--top-ks",
            "4",
            "--output",
            str(sweep_path),
        ],
    )
    assert res_sweep.exit_code == 0, res_sweep.stdout
    assert sweep_path.exists()

    res_synth = runner.invoke(
        app,
        ["generate-eval", "--output", str(synth_path), "--max-samples", "5"],
    )
    assert res_synth.exit_code == 0, res_synth.stdout
    assert synth_path.exists()
