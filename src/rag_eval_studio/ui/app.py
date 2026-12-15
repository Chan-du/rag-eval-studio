"""Interactive 6-Tab Streamlit Workbench for Hybrid RAG, Evals, Sweeps, History & Corpus Ops."""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from rag_eval_studio.evaluation.report import generate_html_report
from rag_eval_studio.evaluation.runner import (
    BenchmarkRunner,
    compare_to_baseline,
    format_markdown_report,
    load_eval_dataset,
)
from rag_eval_studio.evaluation.synth import SyntheticEvalGenerator
from rag_eval_studio.ingestion.chunker import SUPPORTED_EXTENSIONS, load_document_from_bytes
from rag_eval_studio.models import ChunkingStrategy, QueryTransformMode, RetrievalStrategy
from rag_eval_studio.pipeline import RAGPipeline
from rag_eval_studio.tracking import ExperimentTracker

st.set_page_config(
    page_title="RAG Eval Studio",
    page_icon="🔎",
    layout="wide",
)

STRATEGIES: list[RetrievalStrategy] = ["hybrid_rerank", "hybrid", "bm25", "vector"]
CHUNKERS: list[ChunkingStrategy] = ["section", "semantic", "fixed"]
TRANSFORMS: list[QueryTransformMode] = ["none", "prf", "hyde"]


@st.cache_resource
def get_pipeline() -> RAGPipeline:
    pipeline = RAGPipeline()
    pipeline.load_corpus()
    return pipeline


def _available_categories(pipeline: RAGPipeline) -> list[str]:
    return sorted(
        {
            str(doc.metadata["category"])
            for doc in pipeline.documents
            if doc.metadata.get("category")
        }
    )


def main() -> None:
    pipeline = get_pipeline()
    tracker = ExperimentTracker(pipeline.cfg.tracker_db_path)

    st.title("🔎 RAG Eval Studio")
    st.caption(
        "Hybrid Retrieval (BM25+ · Dense Vector · RRF · Stage-2 Reranker), Semantic Chunking, "
        "PRF/HyDE Query Expansion, HTML Reports, SQLite Experiment Tracking & Sweeps"
    )

    with st.sidebar:
        st.header("Retrieval & Chunking")
        strategy: RetrievalStrategy = st.selectbox("Primary Strategy", options=STRATEGIES, index=0)
        transform: QueryTransformMode = st.selectbox(
            "Query Transform",
            options=TRANSFORMS,
            index=0,
            help="none = raw query | prf = local Pseudo-Relevance Feedback | hyde = LLM hypothetical doc",
        )
        top_k = st.slider("Top-K Chunks", min_value=1, max_value=10, value=4)
        alpha = st.slider("Hybrid Alpha (Dense Weight)", 0.0, 1.0, 0.5, 0.1)
        rrf_k = st.number_input("RRF Smoothing (k)", min_value=1, max_value=200, value=60)

        categories = _available_categories(pipeline)
        selected_cat = st.selectbox("Metadata Filter (category)", ["(All Categories)"] + categories)
        active_filters = {"category": selected_cat} if selected_cat != "(All Categories)" else None

        st.divider()
        st.subheader("Live Chunking Mode")
        new_chunker: ChunkingStrategy = st.selectbox(
            "Chunker",
            options=CHUNKERS,
            index=CHUNKERS.index(pipeline.chunking_strategy),
        )
        new_csize = st.slider("Chunk Size (chars)", 250, 900, int(pipeline.chunk_size), 50)
        if st.button("Apply Chunking & Reindex"):
            overlap = max(20, int(new_csize * 0.18))
            pipeline.rechunk(chunk_size=new_csize, chunk_overlap=overlap, chunking_strategy=new_chunker)
            st.success(f"Reindexed with `{new_chunker}` ({len(pipeline.chunks)} chunks).")

        st.divider()
        telemetry = pipeline.telemetry()
        col_a, col_b = st.columns(2)
        col_a.metric("Docs", telemetry["documents_indexed"])
        col_b.metric("Chunks", telemetry["chunks_indexed"])
        st.caption(
            f"Cache Hit Rate: `{telemetry['cache']['hit_rate'] * 100:.1f}%` | "
            f"Queries: `{telemetry['total_queries']}`"
        )
        st.caption(f"LLM: `{pipeline.llm.provider_name}/{pipeline.llm.model_name}`")
        st.caption(f"Embedder: `{pipeline.embedder.provider_name}/{pipeline.embedder.model_name}`")

    tab_play, tab_bench, tab_sweep, tab_hist, tab_synth, tab_corpus = st.tabs(
        [
            "💬 Playground & A/B Diff",
            "📊 Evaluation & HTML Report",
            "🧪 Hyperparameter Sweep",
            "📈 Experiment History",
            "✨ Synthetic Eval Generator",
            "📚 Knowledge Base Manager",
        ]
    )

    # ── Tab 1: Playground & A/B Diff ───────────────────────────────────────────
    with tab_play:
        preset_queries = [
            "How do KV caching and PagedAttention work together to optimize LLM memory?",
            "Why does keeping all requests locked together in one batch waste GPU cycles when responses finish at different lengths?",
            "How does Matryoshka Representation Learning (MRL) reduce vector storage costs?",
            "How do ReAct tool guardrails and prompt injection defenses protect agentic RAG pipelines?",
            "What was the exact 1998 maritime tariff for exporting Antarctic krill to Norway?",
        ]
        selected_preset = st.selectbox("Sample Questions", options=["(Custom)"] + preset_queries)
        default_q = "" if selected_preset == "(Custom)" else selected_preset
        user_query = st.text_input("Ask a question over your indexed corpus:", value=default_q)

        ab_mode = st.toggle("Enable Side-by-Side A/B Strategy Comparison", value=False)
        compare_strategy: RetrievalStrategy = "bm25"
        if ab_mode:
            compare_strategy = st.selectbox(
                "Compare against Strategy B",
                options=[s for s in STRATEGIES if s != strategy],
            )

        if st.button("Run Query", type="primary") and user_query.strip():
            resp_a = pipeline.query(
                query=user_query.strip(),
                strategy=strategy,
                top_k=top_k,
                alpha=alpha,
                rrf_k=int(rrf_k),
                filters=active_filters,
                query_transform=transform,
            )

            if not ab_mode:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total Latency", f"{resp_a.total_latency_ms:.2f} ms")
                c2.metric("Cache Hit", "Yes" if resp_a.cache_hit else "No")
                c3.metric("Citations", len(resp_a.citations))
                c4.metric("Status", "Abstained" if resp_a.abstained else "Grounded")

                if resp_a.expanded_query:
                    st.caption(f"Expanded query (`{transform}`): `{resp_a.expanded_query}`")

                st.subheader("Grounded Answer")
                if resp_a.abstained:
                    st.warning(resp_a.answer)
                else:
                    st.info(resp_a.answer)

                st.subheader("Retrieved Evidence")
                for idx, rc in enumerate(resp_a.retrieved_chunks, start=1):
                    with st.expander(
                        f"[{idx}] {rc.chunk.title} — {rc.chunk.section} "
                        f"(score={rc.score:.4f}, retriever={rc.retriever})",
                        expanded=(idx == 1),
                    ):
                        st.write(rc.chunk.text)
                        st.caption(
                            f"chunk_id: `{rc.chunk.chunk_id}` | doc_id: `{rc.chunk.doc_id}` | "
                            f"metadata: `{rc.chunk.metadata}`"
                        )
            else:
                resp_b = pipeline.query(
                    query=user_query.strip(),
                    strategy=compare_strategy,
                    top_k=top_k,
                    alpha=alpha,
                    rrf_k=int(rrf_k),
                    filters=active_filters,
                    query_transform=transform,
                )
                left, right = st.columns(2)
                for col, resp in [(left, resp_a), (right, resp_b)]:
                    with col:
                        st.subheader(f"`{resp.strategy}` ({resp.total_latency_ms:.2f} ms)")
                        if resp.abstained:
                            st.warning(resp.answer)
                        else:
                            st.info(resp.answer)
                        for idx, rc in enumerate(resp.retrieved_chunks, start=1):
                            st.caption(
                                f"[{idx}] **{rc.chunk.doc_id}** — {rc.chunk.section} (`{rc.score:.4f}`)"
                            )

    # ── Tab 2: Evaluation & HTML Report ────────────────────────────────────────
    with tab_bench:
        st.subheader("Automated Retrieval, Grounding, Attribution & Failure Diagnosis")
        col_run, col_tag = st.columns([1, 2])
        run_tag = col_tag.text_input("Experiment Tag (optional)", value="")
        log_to_db = st.checkbox("Log run to SQLite Experiment Tracker", value=True)

        if col_run.button("Run Full 4-Strategy Benchmark", type="primary"):
            samples = load_eval_dataset()
            runner = BenchmarkRunner(pipeline, tracker=tracker)
            results = runner.compare_strategies(
                samples=samples,
                top_k=top_k,
                alpha=alpha,
                query_transform=transform,
                log_run=log_to_db,
                tag=run_tag,
            )
            st.session_state["last_benchmark"] = results

        results = st.session_state.get("last_benchmark")
        if results:
            summary_df = pd.DataFrame(
                [
                    {
                        "Strategy": r.strategy,
                        "Hit@K": r.avg_hit_at_k,
                        "Recall@K": r.avg_recall_at_k,
                        "Precision@K": r.avg_precision_at_k,
                        "MRR": r.avg_mrr,
                        "NDCG@K": r.avg_ndcg_at_k,
                        "Faithfulness": r.avg_faithfulness,
                        "Cite Attr.": r.avg_citation_attribution,
                        "ROUGE-L": r.avg_rouge_l,
                        "Abstention": r.abstention_accuracy,
                        "P95 ms": r.p95_latency_ms,
                    }
                    for r in results
                ]
            )
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

            melted = summary_df.melt(
                id_vars=["Strategy"],
                value_vars=["Recall@K", "MRR", "NDCG@K", "Faithfulness", "Cite Attr.", "Abstention"],
                var_name="Metric",
                value_name="Score",
            )
            fig = px.bar(
                melted,
                x="Metric",
                y="Score",
                color="Strategy",
                barmode="group",
                range_y=[0, 1.05],
                title=f"RAG Strategy Comparison (Chunker={pipeline.chunking_strategy}, Top-K={top_k})",
            )
            st.plotly_chart(fig, use_container_width=True)

            b1, b2, b3, b4 = st.columns(4)
            if b1.button("Pin as Baseline"):
                st.session_state["baseline_benchmark"] = results
                st.success("Pinned baseline.")
            b2.download_button(
                "Download HTML Report",
                data=generate_html_report(results),
                file_name="rag_benchmark_report.html",
                mime="text/html",
            )
            b3.download_button(
                "Download JSON",
                data=json.dumps([r.model_dump() for r in results], indent=2),
                file_name="rag_benchmark_report.json",
                mime="application/json",
            )
            b4.download_button(
                "Download Markdown",
                data=format_markdown_report(results),
                file_name="rag_benchmark_report.md",
                mime="text/markdown",
            )

            baseline = st.session_state.get("baseline_benchmark")
            if baseline:
                st.subheader("Regression Diff vs Pinned Baseline")
                diff_report = compare_to_baseline(baseline, results)
                st.dataframe(
                    pd.DataFrame([d.model_dump() for d in diff_report.deltas]),
                    use_container_width=True,
                    hide_index=True,
                )

            with st.expander("Failure-Mode & Per-Sample Breakdown (`hybrid_rerank`)"):
                hr = next((r for r in results if r.strategy == "hybrid_rerank"), results[0])
                st.dataframe(
                    pd.DataFrame(
                        [
                            s.model_dump(exclude={"generated_answer", "judge_score"})
                            for s in hr.samples
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

    # ── Tab 3: Hyperparameter & Chunking Sweep ─────────────────────────────────
    with tab_sweep:
        st.subheader("Automated Hyperparameter & Chunking Grid Search")
        c1, c2, c3, c4 = st.columns(4)
        sweep_chunkers: list[ChunkingStrategy] = c1.multiselect(
            "Chunking Modes",
            options=CHUNKERS,
            default=["fixed", "section", "semantic"],
        )
        sweep_sizes = c2.multiselect("Chunk Sizes", [250, 350, 450, 650], default=[350, 450])
        sweep_alphas = c3.multiselect("Dense Alphas", [0.0, 0.25, 0.5, 0.75, 1.0], default=[0.25, 0.5, 0.75])
        sweep_ks = c4.multiselect("Top-K Values", [3, 4, 5], default=[4])

        if (
            st.button("Run Grid Sweep", type="primary")
            and sweep_chunkers
            and sweep_sizes
            and sweep_alphas
            and sweep_ks
        ):
            samples = load_eval_dataset()
            runner = BenchmarkRunner(pipeline)
            points = runner.run_hyperparameter_sweep(
                samples=samples,
                chunk_sizes=sweep_sizes,
                alphas=sweep_alphas,
                top_ks=sweep_ks,
                chunking_strategies=sweep_chunkers,
                strategy=strategy,
            )
            sweep_df = pd.DataFrame([p.model_dump() for p in points])
            best = points[0]
            st.success(
                f"Winner: chunker={best.chunking_strategy}, chunk_size={best.chunk_size}, "
                f"top_k={best.top_k}, alpha={best.alpha} -> Composite={best.composite_score:.4f}"
            )
            st.dataframe(sweep_df, use_container_width=True, hide_index=True)
            scatter = px.scatter(
                sweep_df,
                x="avg_latency_ms",
                y="composite_score",
                color="chunking_strategy",
                symbol="chunk_size",
                hover_data=["alpha", "avg_recall_at_k", "avg_mrr", "avg_ndcg_at_k"],
                title="Chunking & Fusion Quality vs Latency Frontier",
            )
            st.plotly_chart(scatter, use_container_width=True)

    # ── Tab 4: SQLite Experiment History ───────────────────────────────────────
    with tab_hist:
        st.subheader("SQLite Experiment Run History")
        runs = tracker.list_runs(limit=100)
        if not runs:
            st.info("No logged experiment runs yet. Run a benchmark in Tab 2 or `rag-eval benchmark --track`.")
        else:
            hist_df = pd.DataFrame([r.model_dump() for r in runs])
            st.dataframe(hist_df, use_container_width=True, hide_index=True)
            trend_fig = px.line(
                hist_df.iloc[::-1],
                x="created_at",
                y="avg_ndcg_at_k",
                color="strategy",
                markers=True,
                title="NDCG@K Trend Across Logged Experiment Runs",
            )
            st.plotly_chart(trend_fig, use_container_width=True)

    # ── Tab 5: Synthetic Eval Generator ────────────────────────────────────────
    with tab_synth:
        st.subheader("Bootstrap a Golden Eval Dataset from Your Corpus")
        num_synth = st.slider("Number of Eval Questions", 4, 30, 12)
        include_neg = st.checkbox("Include unanswerable hallucination check", value=True)
        if st.button("Generate Synthetic Eval Dataset", type="primary"):
            gen = SyntheticEvalGenerator(llm=pipeline.llm)
            generated = gen.generate(
                chunks=pipeline.chunks,
                max_samples=num_synth,
                include_unanswerable=include_neg,
            )
            st.dataframe(pd.DataFrame([s.model_dump() for s in generated]), use_container_width=True, hide_index=True)
            st.download_button(
                "Download Synthetic eval_dataset.json",
                data=json.dumps([s.model_dump() for s in generated], indent=2),
                file_name="synthetic_eval_dataset.json",
                mime="application/json",
            )

    # ── Tab 6: Knowledge Base Manager ──────────────────────────────────────────
    with tab_corpus:
        st.subheader("Upload Documents (PDF, Markdown, TXT, JSON, JSONL, CSV, Code)")
        col_up, col_cat = st.columns([3, 1])
        uploaded = col_up.file_uploader(
            "Upload a file to index",
            type=[ext.lstrip(".") for ext in sorted(SUPPORTED_EXTENSIONS)],
        )
        custom_cat = col_cat.text_input("Category tag (optional)", value="custom")

        if uploaded is not None and st.button("Index Uploaded File", type="primary"):
            docs = load_document_from_bytes(
                filename=uploaded.name,
                data=uploaded.read(),
                base_metadata={"category": custom_cat} if custom_cat.strip() else None,
            )
            total_chunks = pipeline.ingest_documents(docs, replace=False)
            st.success(f"Indexed `{uploaded.name}` ({len(docs)} doc(s)) — total chunks: {total_chunks}")

        p1, p2 = st.columns(2)
        if p1.button("Save Index to Disk (.rag_index)"):
            saved = pipeline.save_index()
            st.success(f"Saved index to `{saved}`")
        if p2.button("Reload Corpus Defaults"):
            count = pipeline.load_corpus()
            st.info(f"Reloaded default corpus ({count} chunks).")

        st.subheader("Indexed Documents")
        doc_rows = [
            {
                "doc_id": d.doc_id,
                "title": d.title,
                "category": d.metadata.get("category", ""),
                "source": d.source,
                "characters": len(d.content),
                "chunks": sum(1 for c in pipeline.chunks if c.doc_id == d.doc_id),
            }
            for d in pipeline.documents
        ]
        st.dataframe(pd.DataFrame(doc_rows), use_container_width=True, hide_index=True)

        if pipeline.documents:
            del_id = st.selectbox("Delete Document", options=[d.doc_id for d in pipeline.documents])
            if st.button("Remove Selected Document"):
                pipeline.delete_document(del_id)
                st.warning(f"Removed `{del_id}` from index.")
                st.rerun()


if __name__ == "__main__":
    main()
