"""Production CLI (`rag-eval`) for indexing, querying, benchmarking, reports, history & CI gates."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from rag_eval_studio.config import settings
from rag_eval_studio.evaluation.report import generate_html_report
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
from rag_eval_studio.models import ChunkingStrategy, QueryTransformMode, RetrievalStrategy
from rag_eval_studio.pipeline import RAGPipeline
from rag_eval_studio.tracking import ExperimentTracker

app = typer.Typer(
    name="rag-eval",
    help="RAG Eval Studio CLI — Hybrid RAG, Semantic Chunking, Benchmarks, HTML Reports, Sweeps & CI Gates.",
    no_args_is_help=True,
)
console = Console()


def _load_pipeline(
    corpus: Path | None = None,
    index_dir: Path | None = None,
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
    chunking: ChunkingStrategy = settings.chunking_strategy,
) -> RAGPipeline:
    pipeline = RAGPipeline(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        chunking_strategy=chunking,
    )
    if index_dir is not None and (index_dir / "documents.json").exists() and corpus is None:
        pipeline.load_index(index_dir)
    else:
        pipeline.load_corpus(corpus or settings.corpus_dir)
    return pipeline


def _parse_filters(raw_filters: list[str] | None) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in raw_filters or []:
        if "=" not in item:
            raise typer.BadParameter(f"Filter must use key=value syntax, got '{item}'")
        k, v = item.split("=", 1)
        parsed[k.strip()] = v.strip()
    return parsed


@app.command()
def ingest(
    corpus: Path = typer.Argument(
        settings.corpus_dir,
        help="Path to a document file or directory (MD, TXT, PDF, JSON, JSONL, CSV, code).",
    ),
    index_dir: Path = typer.Option(
        settings.index_dir,
        "--index-dir",
        "-o",
        help="Directory to persist the built index.",
    ),
    chunking: ChunkingStrategy = typer.Option(
        "section",
        "--chunking",
        help="Chunking strategy: fixed | section | semantic",
    ),
    chunk_size: int = typer.Option(settings.chunk_size, help="Target chunk size in characters."),
    chunk_overlap: int = typer.Option(settings.chunk_overlap, help="Overlap between chunks."),
) -> None:
    """Ingest documents, build hybrid indices, and persist them to disk."""
    pipeline = RAGPipeline(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        chunking_strategy=chunking,
    )
    num_chunks = pipeline.load_corpus(corpus)
    saved_path = pipeline.save_index(index_dir)
    console.print(
        Panel.fit(
            f"[bold green]Indexed {len(pipeline.documents)} documents into {num_chunks} chunks.[/bold green]\n"
            f"Chunking: [cyan]{chunking}[/cyan] (size={chunk_size}, overlap={chunk_overlap})\n"
            f"Embedder: [cyan]{pipeline.embedder.provider_name}/{pipeline.embedder.model_name}[/cyan]\n"
            f"Saved to: [bold]{saved_path}[/bold]",
            title="RAG Eval Studio — Ingest",
        )
    )


@app.command()
def query(
    question: str = typer.Argument(..., help="Natural-language question to ask the knowledge base."),
    strategy: RetrievalStrategy = typer.Option(
        "hybrid_rerank",
        "--strategy",
        "-s",
        help="Retrieval strategy: bm25 | vector | hybrid | hybrid_rerank",
    ),
    transform: QueryTransformMode = typer.Option(
        "none",
        "--transform",
        "-t",
        help="Query transformation: none | prf | hyde",
    ),
    top_k: int = typer.Option(4, "--top-k", "-k", help="Number of chunks to retrieve."),
    alpha: float = typer.Option(0.5, "--alpha", help="Dense vector weight in RRF (0.0 to 1.0)."),
    filter_expr: list[str] | None = typer.Option(
        None,
        "--filter",
        "-f",
        help="Metadata filter in key=value format (repeatable).",
    ),
    corpus: Path | None = typer.Option(None, "--corpus", help="Corpus directory override."),
    index_dir: Path | None = typer.Option(None, "--index-dir", help="Persisted index directory."),
) -> None:
    """Query the RAG pipeline and display grounded answers with citations."""
    filters = _parse_filters(filter_expr)
    pipeline = _load_pipeline(corpus=corpus, index_dir=index_dir)
    response = pipeline.query(
        query=question,
        strategy=strategy,
        top_k=top_k,
        alpha=alpha,
        filters=filters or None,
        query_transform=transform,
    )

    status_badge = "[yellow]ABSTAINED[/yellow]" if response.abstained else "[green]GROUNDED[/green]"
    console.print(
        Panel(
            response.answer,
            title=f"Answer ({response.strategy} | {status_badge} | {response.total_latency_ms:.2f} ms)",
            border_style="yellow" if response.abstained else "green",
        )
    )
    if response.expanded_query:
        console.print(f"[dim]Expanded query ({transform}): {response.expanded_query}[/dim]")

    if response.retrieved_chunks:
        table = Table(title="Retrieved Evidence", show_lines=True)
        table.add_column("#", justify="right", style="cyan")
        table.add_column("Doc / Section", style="bold")
        table.add_column("Score", justify="right")
        table.add_column("Snippet")
        for idx, rc in enumerate(response.retrieved_chunks, start=1):
            snippet = rc.chunk.text[:140].replace("\n", " ")
            if len(rc.chunk.text) > 140:
                snippet += "..."
            table.add_row(
                str(idx),
                f"{rc.chunk.doc_id}\n[dim]{rc.chunk.section}[/dim]",
                f"{rc.score:.4f}",
                snippet,
            )
        console.print(table)


@app.command()
def benchmark(
    dataset: Path = typer.Option(
        settings.eval_dataset_path,
        "--dataset",
        "-d",
        help="Path to golden Q&A evaluation JSON dataset.",
    ),
    corpus: Path | None = typer.Option(None, "--corpus", help="Corpus directory override."),
    index_dir: Path | None = typer.Option(None, "--index-dir", help="Persisted index directory."),
    strategies: str = typer.Option(
        "bm25,vector,hybrid,hybrid_rerank",
        "--strategies",
        help="Comma-separated list of strategies to benchmark.",
    ),
    chunking: ChunkingStrategy = typer.Option("section", "--chunking"),
    transform: QueryTransformMode = typer.Option("none", "--transform", "-t"),
    top_k: int = typer.Option(4, "--top-k", "-k"),
    alpha: float = typer.Option(0.5, "--alpha"),
    llm_judge: bool = typer.Option(False, "--llm-judge", help="Enable optional LLM-as-a-Judge."),
    track: bool = typer.Option(False, "--track", help="Log runs to SQLite experiment tracker."),
    tag: str = typer.Option("", "--tag", help="Optional tag for tracked experiment runs."),
    tracker_db: Path = typer.Option(settings.tracker_db_path, "--tracker-db"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Save full JSON report."),
    markdown: Path | None = typer.Option(None, "--markdown", help="Save Markdown summary table."),
    html_out: Path | None = typer.Option(None, "--html", help="Save standalone HTML report."),
) -> None:
    """Benchmark retrieval strategies side-by-side on a golden evaluation dataset."""
    pipeline = _load_pipeline(corpus=corpus, index_dir=index_dir, chunking=chunking)
    samples = load_eval_dataset(dataset)
    strategy_list: list[RetrievalStrategy] = [
        s.strip() for s in strategies.split(",") if s.strip()
    ]  # type: ignore[assignment]

    tracker = ExperimentTracker(tracker_db) if track else None
    runner = BenchmarkRunner(pipeline, tracker=tracker)
    results = runner.compare_strategies(
        samples=samples,
        strategies=strategy_list,
        top_k=top_k,
        alpha=alpha,
        query_transform=transform,
        use_llm_judge=llm_judge,
        log_run=track,
        tag=tag,
    )

    table = Table(
        title=f"RAG Eval Studio Benchmark ({len(samples)} samples | chunking={chunking} | Top-K={top_k})"
    )
    for col in [
        "Strategy",
        "Hit@K",
        "Recall@K",
        "Prec@K",
        "MRR",
        "NDCG@K",
        "Faith.",
        "CiteAttr",
        "ROUGE-L",
        "Abst.",
        "Latency (avg/p95 ms)",
    ]:
        table.add_column(col, justify="right" if col != "Strategy" else "left")

    for r in results:
        abst = f"{r.abstention_accuracy:.3f}" if r.abstention_accuracy is not None else "n/a"
        table.add_row(
            f"[bold cyan]{r.strategy}[/bold cyan]",
            f"{r.avg_hit_at_k:.3f}",
            f"{r.avg_recall_at_k:.3f}",
            f"{r.avg_precision_at_k:.3f}",
            f"{r.avg_mrr:.3f}",
            f"{r.avg_ndcg_at_k:.3f}",
            f"{r.avg_faithfulness:.3f}",
            f"{r.avg_citation_attribution:.3f}",
            f"{r.avg_rouge_l:.3f}",
            abst,
            f"{r.avg_latency_ms:.2f} / {r.p95_latency_ms:.2f}",
        )
    console.print(table)

    if track:
        console.print(f"[cyan]Logged {len(results)} run(s) to SQLite tracker -> {tracker_db}[/cyan]")
    if output is not None:
        save_benchmark_results(results, output)
        console.print(f"[green]Saved JSON report -> {output}[/green]")
    if markdown is not None:
        markdown.parent.mkdir(parents=True, exist_ok=True)
        markdown.write_text(format_markdown_report(results) + "\n", encoding="utf-8")
        console.print(f"[green]Saved Markdown report -> {markdown}[/green]")
    if html_out is not None:
        generate_html_report(results, output_path=html_out)
        console.print(f"[green]Saved HTML report -> {html_out}[/green]")


@app.command()
def report(
    dataset: Path = typer.Option(settings.eval_dataset_path, "--dataset", "-d"),
    corpus: Path | None = typer.Option(None, "--corpus"),
    output: Path = typer.Option(Path("reports/benchmark_report.html"), "--output", "-o"),
    top_k: int = typer.Option(4, "--top-k", "-k"),
    chunking: ChunkingStrategy = typer.Option("section", "--chunking"),
    transform: QueryTransformMode = typer.Option("none", "--transform", "-t"),
) -> None:
    """Run all 4 retrieval strategies and generate a standalone dark-mode HTML report."""
    pipeline = _load_pipeline(corpus=corpus, chunking=chunking)
    samples = load_eval_dataset(dataset)
    runner = BenchmarkRunner(pipeline)
    results = runner.compare_strategies(samples=samples, top_k=top_k, query_transform=transform)
    generate_html_report(results, output_path=output)
    console.print(f"[bold green]Generated executive HTML report -> {output}[/bold green]")


@app.command()
def history(
    limit: int = typer.Option(20, "--limit", "-n", help="Number of recent experiment runs to show."),
    strategy: str | None = typer.Option(None, "--strategy", "-s", help="Filter by strategy."),
    tracker_db: Path = typer.Option(settings.tracker_db_path, "--tracker-db"),
) -> None:
    """View historical benchmark runs logged in the SQLite experiment tracker."""
    tracker = ExperimentTracker(tracker_db)
    runs = tracker.list_runs(limit=limit, strategy=strategy)
    if not runs:
        console.print("[yellow]No logged runs found. Run `rag-eval benchmark --track` first.[/yellow]")
        return

    table = Table(title=f"Experiment History ({len(runs)} runs)")
    for col in [
        "Run ID",
        "Timestamp (UTC)",
        "Commit",
        "Strategy",
        "Chunker",
        "K",
        "Recall@K",
        "MRR",
        "NDCG@K",
        "Faith.",
        "P95 ms",
        "Tag",
    ]:
        table.add_column(col)

    for run in runs:
        table.add_row(
            run.run_id,
            run.created_at,
            run.git_commit,
            f"[cyan]{run.strategy}[/cyan]",
            f"{run.chunking_strategy}:{run.chunk_size}",
            str(run.top_k),
            f"{run.avg_recall_at_k:.3f}",
            f"{run.avg_mrr:.3f}",
            f"{run.avg_ndcg_at_k:.3f}",
            f"{run.avg_faithfulness:.3f}",
            f"{run.p95_latency_ms:.2f}",
            run.tag,
        )
    console.print(table)


@app.command()
def gate(
    dataset: Path = typer.Option(settings.eval_dataset_path, "--dataset", "-d"),
    corpus: Path | None = typer.Option(None, "--corpus"),
    strategy: RetrievalStrategy = typer.Option("hybrid_rerank", "--strategy", "-s"),
    transform: QueryTransformMode = typer.Option("none", "--transform", "-t"),
    top_k: int = typer.Option(4, "--top-k", "-k"),
    alpha: float = typer.Option(0.5, "--alpha"),
    min_recall: float = typer.Option(0.85, help="Minimum required Recall@K."),
    min_mrr: float = typer.Option(0.85, help="Minimum required MRR."),
    min_ndcg: float = typer.Option(0.85, help="Minimum required NDCG@K."),
    min_faithfulness: float = typer.Option(0.85, help="Minimum required Faithfulness."),
    min_abstention: float = typer.Option(0.80, help="Minimum required Abstention Accuracy."),
) -> None:
    """CI/CD quality gate — exits with code 1 if RAG metrics fall below thresholds."""
    pipeline = _load_pipeline(corpus=corpus)
    samples = load_eval_dataset(dataset)
    runner = BenchmarkRunner(pipeline)
    result = runner.evaluate_strategy(
        samples=samples,
        strategy=strategy,
        top_k=top_k,
        alpha=alpha,
        query_transform=transform,
    )
    passed, failures = check_quality_gates(
        result,
        min_recall=min_recall,
        min_mrr=min_mrr,
        min_ndcg=min_ndcg,
        min_faithfulness=min_faithfulness,
        min_abstention=min_abstention,
    )

    if passed:
        console.print(
            Panel.fit(
                f"[bold green]QUALITY GATE PASSED[/bold green] (`{strategy}`, Top-K={top_k})\n"
                f"Recall@K={result.avg_recall_at_k:.3f} | MRR={result.avg_mrr:.3f} | "
                f"NDCG@K={result.avg_ndcg_at_k:.3f} | Faithfulness={result.avg_faithfulness:.3f} | "
                f"CiteAttr={result.avg_citation_attribution:.3f} | Abstention={result.abstention_accuracy}",
                border_style="green",
            )
        )
        return

    console.print(
        Panel.fit(
            "[bold red]QUALITY GATE FAILED[/bold red]\n" + "\n".join(f"- {f}" for f in failures),
            border_style="red",
        )
    )
    raise typer.Exit(code=1)


@app.command()
def diff(
    baseline: Path = typer.Argument(..., help="Baseline benchmark JSON report."),
    candidate: Path = typer.Argument(..., help="Candidate benchmark JSON report."),
    tolerance: float = typer.Option(0.02, help="Allowed negative metric drop before failing."),
) -> None:
    """Compare two benchmark JSON reports and fail if regressions exceed tolerance."""
    base_results = load_benchmark_results(baseline)
    cand_results = load_benchmark_results(candidate)
    report_obj = compare_to_baseline(base_results, cand_results, tolerance=tolerance)

    table = Table(title=f"Regression Diff (tolerance={tolerance:.3f})")
    for col in ["Strategy", "Metric", "Baseline", "Candidate", "Delta", "Status"]:
        table.add_column(col)

    for d in report_obj.deltas:
        sign = "+" if d.delta > 0 else ""
        status = "[red]REGRESSED[/red]" if d.regressed else "[green]OK[/green]"
        table.add_row(
            d.strategy,
            d.metric,
            f"{d.baseline:.4f}",
            f"{d.candidate:.4f}",
            f"{sign}{d.delta:.4f}",
            status,
        )
    console.print(table)

    if not report_obj.passed:
        raise typer.Exit(code=1)


@app.command()
def sweep(
    dataset: Path = typer.Option(settings.eval_dataset_path, "--dataset", "-d"),
    corpus: Path | None = typer.Option(None, "--corpus"),
    strategy: RetrievalStrategy = typer.Option("hybrid_rerank", "--strategy", "-s"),
    chunking_strategies: str = typer.Option(
        "fixed,section,semantic",
        "--chunking-strategies",
        help="Comma-separated chunking strategies to compare.",
    ),
    chunk_sizes: str = typer.Option("300,450,650", help="Comma-separated chunk sizes."),
    alphas: str = typer.Option("0.25,0.5,0.75", help="Comma-separated dense RRF weights."),
    top_ks: str = typer.Option("3,5", help="Comma-separated Top-K values."),
    output: Path | None = typer.Option(None, "--output", "-o", help="Optional JSON output path."),
) -> None:
    """Run a hyperparameter grid search over chunking strategy, chunk_size, alpha, and top_k."""
    pipeline = _load_pipeline(corpus=corpus)
    samples = load_eval_dataset(dataset)
    runner = BenchmarkRunner(pipeline)

    chunkers: list[ChunkingStrategy] = [
        c.strip() for c in chunking_strategies.split(",") if c.strip()
    ]  # type: ignore[assignment]
    points = runner.run_hyperparameter_sweep(
        samples=samples,
        chunk_sizes=[int(x.strip()) for x in chunk_sizes.split(",") if x.strip()],
        alphas=[float(x.strip()) for x in alphas.split(",") if x.strip()],
        top_ks=[int(x.strip()) for x in top_ks.split(",") if x.strip()],
        chunking_strategies=chunkers,
        strategy=strategy,
    )

    table = Table(title=f"Hyperparameter Sweep Top Results ({strategy}, {len(points)} configs)")
    for col in [
        "Rank",
        "Chunker",
        "Size",
        "Top-K",
        "Alpha",
        "Recall@K",
        "MRR",
        "NDCG@K",
        "Composite",
        "Latency (ms)",
    ]:
        table.add_column(col, justify="right" if col != "Chunker" else "left")

    for rank, pt in enumerate(points[:10], start=1):
        table.add_row(
            str(rank),
            pt.chunking_strategy,
            str(pt.chunk_size),
            str(pt.top_k),
            f"{pt.alpha:.2f}",
            f"{pt.avg_recall_at_k:.3f}",
            f"{pt.avg_mrr:.3f}",
            f"{pt.avg_ndcg_at_k:.3f}",
            f"[bold green]{pt.composite_score:.4f}[/bold green]",
            f"{pt.avg_latency_ms:.2f}",
        )
    console.print(table)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps([p.model_dump() for p in points], indent=2), encoding="utf-8")
        console.print(f"[green]Saved sweep results -> {output}[/green]")


@app.command("generate-eval")
def generate_eval(
    corpus: Path = typer.Option(settings.corpus_dir, "--corpus", help="Corpus file or directory."),
    output: Path = typer.Option(
        Path("reports/synthetic_eval.json"),
        "--output",
        "-o",
        help="Path to save generated golden evaluation dataset.",
    ),
    max_samples: int = typer.Option(12, "--max-samples", "-n"),
    use_llm: bool = typer.Option(False, "--use-llm", help="Use configured LLM for richer Q&A."),
) -> None:
    """Bootstrap a starter golden evaluation JSON dataset directly from any corpus."""
    pipeline = _load_pipeline(corpus=corpus)
    generator = SyntheticEvalGenerator(llm=pipeline.llm)
    samples = generator.generate(
        chunks=pipeline.chunks,
        max_samples=max_samples,
        use_llm=use_llm,
    )
    saved = generator.save_dataset(samples, output)
    console.print(
        f"[bold green]Generated {len(samples)} evaluation samples from {len(pipeline.documents)} documents -> {saved}[/bold green]"
    )


if __name__ == "__main__":
    app()
