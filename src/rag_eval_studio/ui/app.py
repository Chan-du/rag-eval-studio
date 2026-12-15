"""Streamlit Dashboard for Interactive Hybrid RAG & Automated Evaluation."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from rag_eval_studio.evaluation.runner import BenchmarkRunner, load_eval_dataset
from rag_eval_studio.models import Document, RetrievalStrategy
from rag_eval_studio.pipeline import RAGPipeline

st.set_page_config(
    page_title="RAG Eval Studio",
    page_icon="🔎",
    layout="wide",
)


@st.cache_resource
def get_pipeline() -> RAGPipeline:
    pipeline = RAGPipeline()
    pipeline.load_corpus()
    return pipeline


def main() -> None:
    pipeline = get_pipeline()

    st.title("🔎 RAG Eval Studio")
    st.caption(
        "Hybrid Retrieval (BM25+ + Dense Vector + Reciprocal Rank Fusion), Grounded Citations, "
        "and Automated RAG Evaluation Workbench"
    )

    with st.sidebar:
        st.header("Retrieval Controls")
        strategy: RetrievalStrategy = st.selectbox(
            "Retrieval Strategy",
            options=["hybrid", "bm25", "vector"],
            index=0,
            help="Compare lexical BM25+, dense semantic vector search, and Hybrid RRF.",
        )
        top_k = st.slider("Top-K Chunks", min_value=1, max_value=10, value=4)
        alpha = st.slider(
            "Hybrid Alpha (Dense Weight)",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.1,
            help="0.0 = Pure BM25, 1.0 = Pure Dense Vector, 0.5 = Balanced RRF.",
        )
        rrf_k = st.number_input("RRF Smoothing Constant (k)", min_value=1, max_value=200, value=60)

        st.divider()
        st.subheader("Index Status")
        st.metric("Documents Indexed", len(pipeline.documents))
        st.metric("Chunks Indexed", len(pipeline.chunks))
        st.caption(f"LLM Provider: `{pipeline.llm.provider_name}` (`{pipeline.llm.model_name}`)")

    tab_playground, tab_benchmark, tab_corpus = st.tabs(
        ["💬 Hybrid RAG Playground", "📊 Evaluation Benchmark Lab", "📚 Corpus & Ingestion"]
    )

    with tab_playground:
        preset_queries = [
            "How does Reciprocal Rank Fusion (RRF) combine BM25 and dense vector search?",
            "What are the three components of the RAG Triad?",
            "How do LoRA and QLoRA reduce GPU memory during fine-tuning?",
            "How does FlashAttention reduce memory usage and speed up self-attention?",
            "What guardrails make production ReAct agents reliable?",
        ]
        selected_preset = st.selectbox("Quick Sample Questions", options=["(Custom)"] + preset_queries)
        default_q = "" if selected_preset == "(Custom)" else selected_preset
        user_query = st.text_input("Ask a question over the AI/ML knowledge base:", value=default_q)

        if st.button("Run RAG Query", type="primary") and user_query.strip():
            response = pipeline.query(
                query=user_query.strip(),
                strategy=strategy,
                top_k=top_k,
                alpha=alpha,
                rrf_k=int(rrf_k),
            )

            col1, col2, col3 = st.columns(3)
            col1.metric("Retrieval Latency", f"{response.retrieval_latency_ms:.2f} ms")
            col2.metric("Generation Latency", f"{response.generation_latency_ms:.2f} ms")
            col3.metric("Citations Attached", len(response.citations))

            st.subheader("Grounded Answer")
            st.info(response.answer)

            st.subheader("Retrieved Context & Scores")
            for idx, rc in enumerate(response.retrieved_chunks, start=1):
                with st.expander(
                    f"[{idx}] {rc.chunk.title} — {rc.chunk.section} "
                    f"(score={rc.score:.4f}, retriever={rc.retriever})",
                    expanded=(idx == 1),
                ):
                    st.write(rc.chunk.text)
                    st.caption(f"chunk_id: `{rc.chunk.chunk_id}` | doc_id: `{rc.chunk.doc_id}`")

    with tab_benchmark:
        st.subheader("Automated Retrieval & Groundedness Benchmark")
        st.write(
            "Compare **BM25+**, **Dense Vector**, and **Hybrid RRF** across the curated "
            "golden evaluation dataset using IR metrics (Recall@K, MRR, NDCG@K) and "
            "generation metrics (Faithfulness, Answer Relevance, Citation Precision)."
        )

        if st.button("Run Full Benchmark Comparison", type="primary"):
            samples = load_eval_dataset()
            runner = BenchmarkRunner(pipeline)
            results = runner.compare_strategies(samples=samples, top_k=top_k, alpha=alpha)

            summary_rows = [
                {
                    "Strategy": r.strategy,
                    "Recall@K": r.avg_recall_at_k,
                    "Precision@K": r.avg_precision_at_k,
                    "MRR": r.avg_mrr,
                    "NDCG@K": r.avg_ndcg_at_k,
                    "Faithfulness": r.avg_faithfulness,
                    "Answer Relevance": r.avg_answer_relevance,
                    "Citation Precision": r.avg_citation_precision,
                    "Avg Latency (ms)": r.avg_latency_ms,
                }
                for r in results
            ]
            summary_df = pd.DataFrame(summary_rows)
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

            melted = summary_df.melt(
                id_vars=["Strategy"],
                value_vars=["Recall@K", "MRR", "NDCG@K", "Faithfulness", "Citation Precision"],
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
                title=f"RAG Strategy Comparison (Top-K={top_k}, Alpha={alpha})",
            )
            st.plotly_chart(fig, use_container_width=True)

            with st.expander("Inspect Per-Question Hybrid RRF Results"):
                hybrid_res = next(r for r in results if r.strategy == "hybrid")
                sample_df = pd.DataFrame([s.model_dump(exclude={"generated_answer"}) for s in hybrid_res.samples])
                st.dataframe(sample_df, use_container_width=True, hide_index=True)

    with tab_corpus:
        st.subheader("Ingest New Markdown / Text Document")
        uploaded = st.file_uploader("Upload a .md or .txt file", type=["md", "txt"])
        if uploaded is not None and st.button("Index Uploaded File"):
            text = uploaded.read().decode("utf-8")
            doc_id = uploaded.name.rsplit(".", 1)[0]
            doc = Document(doc_id=doc_id, title=doc_id.replace("_", " ").title(), content=text, source=uploaded.name)
            total_chunks = pipeline.ingest_documents([doc], replace=False)
            st.success(f"Indexed `{uploaded.name}` — total chunks in index: {total_chunks}")

        st.subheader("Indexed Documents")
        doc_rows = [
            {
                "doc_id": d.doc_id,
                "title": d.title,
                "source": d.source,
                "characters": len(d.content),
                "chunks": sum(1 for c in pipeline.chunks if c.doc_id == d.doc_id),
            }
            for d in pipeline.documents
        ]
        st.dataframe(pd.DataFrame(doc_rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
