"""Self-contained dark-mode HTML executive benchmark report generator."""

from __future__ import annotations

import html
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean

from rag_eval_studio.models import StrategyBenchmarkResult


def _bar(value: float, color: str = "#38bdf8") -> str:
    pct = max(0.0, min(100.0, value * 100.0))
    return (
        f'<div class="bar-wrap"><div class="bar-fill" style="width:{pct:.1f}%;background:{color};"></div>'
        f'<span class="bar-label">{value:.3f}</span></div>'
    )


def generate_html_report(
    results: list[StrategyBenchmarkResult],
    title: str = "RAG Eval Studio — Benchmark Report",
    output_path: Path | None = None,
) -> str:
    """Render a standalone HTML report with strategy rankings, category breakdown, and failure drilldown."""
    if not results:
        raise ValueError("Cannot generate HTML report from empty results")

    generated_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    winner = max(
        results,
        key=lambda r: (
            0.35 * r.avg_recall_at_k
            + 0.25 * r.avg_mrr
            + 0.25 * r.avg_ndcg_at_k
            + 0.15 * r.avg_faithfulness
        ),
    )

    strategy_rows = []
    for r in results:
        abst = f"{r.abstention_accuracy:.3f}" if r.abstention_accuracy is not None else "n/a"
        badge = '<span class="badge win">BEST</span>' if r.strategy == winner.strategy else ""
        strategy_rows.append(
            f"""
            <tr>
                <td><strong><code>{html.escape(r.strategy)}</code></strong> {badge}</td>
                <td>{r.top_k}</td>
                <td>{_bar(r.avg_hit_at_k, '#22c55e')}</td>
                <td>{_bar(r.avg_recall_at_k, '#38bdf8')}</td>
                <td>{_bar(r.avg_precision_at_k, '#a78bfa')}</td>
                <td>{_bar(r.avg_mrr, '#f59e0b')}</td>
                <td>{_bar(r.avg_ndcg_at_k, '#34d399')}</td>
                <td>{_bar(r.avg_faithfulness, '#10b981')}</td>
                <td>{_bar(r.avg_citation_attribution, '#06b6d4')}</td>
                <td>{abst}</td>
                <td>{r.avg_latency_ms:.2f} / {r.p95_latency_ms:.2f} ms</td>
            </tr>
            """
        )

    # Category breakdown for winning strategy
    by_cat: dict[str, list[float]] = defaultdict(list)
    by_cat_mrr: dict[str, list[float]] = defaultdict(list)
    failures_counter: Counter[str] = Counter()
    failure_cards: list[str] = []

    for s in winner.samples:
        failures_counter[s.failure_mode] += 1
        if not s.unanswerable:
            by_cat[s.category].append(s.recall_at_k)
            by_cat_mrr[s.category].append(s.mrr)
        if s.failure_mode != "ok":
            failure_cards.append(
                f"""
                <div class="failure-card">
                    <div class="failure-header">
                        <span class="badge fail">{html.escape(s.failure_mode)}</span>
                        <strong>{html.escape(s.sample_id)}</strong> ({html.escape(s.category)})
                    </div>
                    <p><strong>Q:</strong> {html.escape(s.question)}</p>
                    <p class="muted">Expected: <code>{html.escape(str(s.relevant_doc_ids))}</code> |
                    Retrieved: <code>{html.escape(str(s.retrieved_doc_ids))}</code></p>
                </div>
                """
            )

    cat_rows = [
        f"""
        <tr>
            <td><code>{html.escape(cat)}</code></td>
            <td>{len(recalls)}</td>
            <td>{_bar(mean(recalls), '#38bdf8')}</td>
            <td>{_bar(mean(by_cat_mrr[cat]), '#f59e0b')}</td>
        </tr>
        """
        for cat, recalls in sorted(by_cat.items())
    ]

    sample_rows = []
    for s in winner.samples:
        status_cls = "ok" if s.failure_mode == "ok" else "fail"
        sample_rows.append(
            f"""
            <tr>
                <td><code>{html.escape(s.sample_id)}</code></td>
                <td>{html.escape(s.category)}</td>
                <td>{html.escape(s.question)}</td>
                <td>{s.recall_at_k:.2f}</td>
                <td>{s.mrr:.2f}</td>
                <td>{s.faithfulness:.2f}</td>
                <td>{s.citation_attribution:.2f}</td>
                <td><span class="badge {status_cls}">{html.escape(s.failure_mode)}</span></td>
            </tr>
            """
        )

    failure_section = (
        "\n".join(failure_cards)
        if failure_cards
        else '<p class="ok-note">Zero failures detected on the winning strategy across all samples.</p>'
    )

    abst_hero = f"{winner.abstention_accuracy:.3f}" if winner.abstention_accuracy is not None else "n/a"

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)}</title>
<style>
  :root {{
    --bg: #0b1120; --card: #111827; --border: #1f2937;
    --text: #f3f4f6; --muted: #9ca3af; --accent: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 32px; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }}
  .container {{ max-width: 1280px; margin: 0 auto; }}
  header {{ display: flex; justify-content: space-between; align-items: baseline; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 24px; }}
  h1 {{ margin: 0; font-size: 1.75rem; }}
  h2 {{ margin: 28px 0 12px; font-size: 1.15rem; color: #e5e7eb; }}
  .muted {{ color: var(--muted); font-size: 0.875rem; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin-bottom: 24px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }}
  .kpi-label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; }}
  .kpi-val {{ font-size: 1.55rem; font-weight: 700; margin-top: 4px; color: var(--accent); }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 18px; overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
  th, td {{ padding: 10px 10px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: middle; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }}
  .bar-wrap {{ position: relative; background: #1f2937; border-radius: 6px; height: 22px; min-width: 82px; overflow: hidden; }}
  .bar-fill {{ height: 100%; opacity: 0.82; }}
  .bar-label {{ position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; font-size: 0.78rem; font-weight: 600; color: #fff; text-shadow: 0 1px 2px rgba(0,0,0,0.6); }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; }}
  .badge.win {{ background: rgba(56,189,248,0.18); color: #38bdf8; border: 1px solid #38bdf8; }}
  .badge.ok {{ background: rgba(34,197,94,0.18); color: #4ade80; }}
  .badge.fail {{ background: rgba(239,68,68,0.2); color: #f87171; }}
  .failure-card {{ background: #171f31; border-left: 3px solid #f87171; border-radius: 6px; padding: 12px 14px; margin-bottom: 10px; }}
  .ok-note {{ color: #4ade80; font-weight: 600; }}
  code {{ background: #1f2937; padding: 2px 5px; border-radius: 4px; font-size: 0.84em; }}
  details summary {{ cursor: pointer; font-weight: 600; color: var(--accent); padding: 6px 0; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>🔎 {html.escape(title)}</h1>
      <div class="muted">Chunking: <code>{html.escape(winner.chunking_strategy)}</code> (size={winner.chunk_size}) | Query Transform: <code>{html.escape(winner.query_transform)}</code> | Samples: {winner.num_samples}</div>
    </div>
    <div class="muted">Generated {generated_at}</div>
  </header>

  <section class="kpi-grid">
    <div class="kpi"><div class="kpi-label">Winning Strategy</div><div class="kpi-val">{html.escape(winner.strategy)}</div></div>
    <div class="kpi"><div class="kpi-label">Recall@{winner.top_k}</div><div class="kpi-val">{winner.avg_recall_at_k:.3f}</div></div>
    <div class="kpi"><div class="kpi-label">MRR / NDCG@{winner.top_k}</div><div class="kpi-val">{winner.avg_mrr:.3f} / {winner.avg_ndcg_at_k:.3f}</div></div>
    <div class="kpi"><div class="kpi-label">Citation Attribution</div><div class="kpi-val">{winner.avg_citation_attribution:.3f}</div></div>
    <div class="kpi"><div class="kpi-label">Abstention Acc.</div><div class="kpi-val">{abst_hero}</div></div>
    <div class="kpi"><div class="kpi-label">Avg / P95 Latency</div><div class="kpi-val">{winner.avg_latency_ms:.2f} / {winner.p95_latency_ms:.2f} ms</div></div>
  </section>

  <h2>Strategy Comparison</h2>
  <div class="card">
    <table>
      <thead>
        <tr>
          <th>Strategy</th><th>K</th><th>Hit@K</th><th>Recall@K</th><th>Prec@K</th>
          <th>MRR</th><th>NDCG@K</th><th>Faithful.</th><th>Cite Attr.</th><th>Abst.</th><th>Latency (avg/p95)</th>
        </tr>
      </thead>
      <tbody>
        {''.join(strategy_rows)}
      </tbody>
    </table>
  </div>

  <h2>Category Breakdown (<code>{html.escape(winner.strategy)}</code>)</h2>
  <div class="card">
    <table>
      <thead><tr><th>Category</th><th>Questions</th><th>Avg Recall@K</th><th>Avg MRR</th></tr></thead>
      <tbody>{''.join(cat_rows)}</tbody>
    </table>
  </div>

  <h2>Failure Mode Diagnostics (<code>{html.escape(winner.strategy)}</code>)</h2>
  <div class="card">
    <div class="muted" style="margin-bottom:10px;">Summary: {html.escape(str(dict(failures_counter)))}</div>
    {failure_section}
  </div>

  <h2>Sample-Level Drilldown</h2>
  <div class="card">
    <details open>
      <summary>All {len(winner.samples)} Evaluated Samples ({html.escape(winner.strategy)})</summary>
      <table>
        <thead><tr><th>ID</th><th>Category</th><th>Question</th><th>Recall</th><th>MRR</th><th>Faith.</th><th>Attr.</th><th>Status</th></tr></thead>
        <tbody>{''.join(sample_rows)}</tbody>
      </table>
    </details>
  </div>
</div>
</body>
</html>
"""
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(html_doc, encoding="utf-8")
    return html_doc
