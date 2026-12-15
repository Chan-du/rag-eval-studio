"""Runnable Python SDK quickstart: Hybrid RAG, PRF expansion, Caching & HTML Report."""

from pathlib import Path

from rag_eval_studio.evaluation import (
    BenchmarkRunner,
    format_markdown_report,
    generate_html_report,
    load_eval_dataset,
)
from rag_eval_studio.pipeline import RAGPipeline


def main() -> None:
    # 1. Initialize pipeline with semantic chunking & load bundled corpus
    pipeline = RAGPipeline(chunking_strategy="section", chunk_size=450, chunk_overlap=80)
    num_chunks = pipeline.load_corpus()
    print(f"Indexed {len(pipeline.documents)} documents into {num_chunks} chunks.\n")

    # 2. Ask a question with 2-stage Hybrid RRF + Reranking and PRF query expansion
    question = "How do KV caching and PagedAttention work together to optimize LLM memory?"
    resp = pipeline.query(question, strategy="hybrid_rerank", top_k=4, query_transform="prf")
    print(f"Q: {question}")
    print(f"A: {resp.answer}")
    print(f"Citations: {[c.doc_id for c in resp.citations]} | Latency: {resp.total_latency_ms} ms")

    # 3. Repeat the query to verify zero-latency LRU cache hit
    cached = pipeline.query(question, strategy="hybrid_rerank", top_k=4, query_transform="prf")
    print(f"Repeat query -> cache_hit={cached.cache_hit}, latency={cached.total_latency_ms} ms\n")

    # 4. Run full 4-strategy benchmark and export a standalone HTML report
    samples = load_eval_dataset()
    runner = BenchmarkRunner(pipeline)
    results = runner.compare_strategies(samples=samples, top_k=4)
    print(format_markdown_report(results))

    html_path = Path("reports/sdk_benchmark_report.html")
    generate_html_report(results, output_path=html_path)
    print(f"\nSaved executive HTML report to {html_path}")


if __name__ == "__main__":
    main()
