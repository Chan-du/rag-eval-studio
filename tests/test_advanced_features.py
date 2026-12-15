"""Tests for semantic chunking, context packing, PRF expansion, caching, attribution, HTML reports & SQLite tracker."""

import time
from pathlib import Path

from rag_eval_studio.cache import QueryCache
from rag_eval_studio.evaluation.metrics import citation_attribution_score
from rag_eval_studio.evaluation.report import generate_html_report
from rag_eval_studio.evaluation.runner import BenchmarkRunner, load_eval_dataset
from rag_eval_studio.ingestion.chunker import DocumentChunker
from rag_eval_studio.models import Chunk, Document, RetrievedChunk
from rag_eval_studio.pipeline import RAGPipeline
from rag_eval_studio.retrieval.context_packer import ContextPacker
from rag_eval_studio.retrieval.query_transform import QueryTransformer
from rag_eval_studio.tracking import ExperimentTracker


def test_fixed_section_and_semantic_chunking() -> None:
    doc = Document(
        doc_id="mixed_topics",
        title="Mixed Engineering Guide",
        content=(
            "# Mixed Engineering Guide\n\n"
            "## Systems\n"
            "PostgreSQL MVCC tracks tuple visibility across concurrent transactions using transaction IDs. "
            "Vacuum processes reclaim dead tuples and prevent transaction ID wraparound failures. "
            "Kubernetes schedulers assign pods to worker nodes based on CPU requests and affinity rules. "
            "Horizontal Pod Autoscalers adjust replica counts dynamically using custom Prometheus metrics."
        ),
    )

    fixed_chunks = DocumentChunker(chunk_size=180, chunk_overlap=30, strategy="fixed").chunk_document(doc)
    section_chunks = DocumentChunker(chunk_size=240, chunk_overlap=30, strategy="section").chunk_document(doc)
    semantic_chunks = DocumentChunker(chunk_size=260, chunk_overlap=30, strategy="semantic").chunk_document(doc)

    assert len(fixed_chunks) >= 2
    assert len(section_chunks) >= 2
    assert len(semantic_chunks) >= 2
    assert all(c.metadata["chunking_strategy"] == "semantic" for c in semantic_chunks)


def test_context_packer_dedup_budget_and_lost_in_middle() -> None:
    def _mk(cid: str, text: str, score: float, rank: int) -> RetrievedChunk:
        return RetrievedChunk(
            chunk=Chunk(chunk_id=cid, doc_id="d1", title="T", section="S", text=text, chunk_index=rank),
            score=score,
            rank=rank,
            retriever="hybrid_rerank",
        )

    c1 = _mk("c1", "PagedAttention manages KV cache blocks cleanly in non-contiguous GPU memory.", 0.95, 1)
    c1_dup = _mk("c1_dup", "PagedAttention manages KV cache blocks cleanly in non-contiguous GPU memory.", 0.90, 2)
    c2 = _mk("c2", "FlashAttention tiles Q K V blocks in fast GPU SRAM for exact attention.", 0.85, 3)
    c3 = _mk("c3", "Speculative decoding verifies draft model tokens in parallel forward passes.", 0.80, 4)
    c4 = _mk("c4", "Matryoshka Representation Learning truncates vector dimensions cleanly.", 0.75, 5)

    packer = ContextPacker(max_context_tokens=500, dedup_threshold=0.82, lost_in_middle=True)
    packed = packer.pack([c1, c1_dup, c2, c3, c4])

    ids = [rc.chunk.chunk_id for rc in packed]
    assert "c1_dup" not in ids
    assert len(ids) == 4
    # Lost-in-the-middle places #1 at front and #2 at end
    assert ids[0] == "c1"
    assert ids[-1] == "c2"


def test_query_cache_hit_invalidation_and_lru_eviction() -> None:
    pipeline = RAGPipeline(enable_cache=True)
    pipeline.load_corpus()

    r1 = pipeline.query("How does FlashAttention work?", strategy="hybrid_rerank")
    r2 = pipeline.query("How does FlashAttention work?", strategy="hybrid_rerank")
    assert r1.cache_hit is False
    assert r2.cache_hit is True
    assert pipeline.cache.stats()["hits"] == 1

    # Ingesting invalidates cache
    pipeline.ingest_documents(
        [Document(doc_id="extra_doc", title="Extra", content="New content invalidates stale cache entries.")]
    )
    r3 = pipeline.query("How does FlashAttention work?", strategy="hybrid_rerank")
    assert r3.cache_hit is False

    # Direct LRU eviction & TTL check
    small_cache = QueryCache(max_size=1, ttl_seconds=1)
    small_cache.put("k1", r1)
    small_cache.put("k2", r1)
    assert small_cache.get("k1") is None
    assert small_cache.get("k2") is not None
    time.sleep(1.05)
    assert small_cache.get("k2") is None


def test_citation_attribution_catches_misattribution() -> None:
    rc1 = RetrievedChunk(
        chunk=Chunk(
            chunk_id="c1",
            doc_id="d1",
            title="FlashAttention",
            section="SRAM",
            text="FlashAttention tiles Q K V blocks inside GPU SRAM to speed up attention.",
            chunk_index=0,
        ),
        score=0.9,
        rank=1,
        retriever="hybrid",
    )
    rc2 = RetrievedChunk(
        chunk=Chunk(
            chunk_id="c2",
            doc_id="d2",
            title="DPO",
            section="Alignment",
            text="Direct Preference Optimization aligns language models on chosen and rejected pairs.",
            chunk_index=0,
        ),
        score=0.8,
        rank=2,
        retriever="hybrid",
    )

    correct = "FlashAttention tiles Q K V blocks inside GPU SRAM [1]. Direct Preference Optimization aligns language models [2]."
    swapped = "FlashAttention tiles Q K V blocks inside GPU SRAM [2]. Direct Preference Optimization aligns language models [1]."

    assert citation_attribution_score(correct, [rc1, rc2]) >= 0.9
    assert citation_attribution_score(swapped, [rc1, rc2]) < 0.25


def test_prf_expansion_guardrail_and_tracker_and_html_report(tmp_path: Path) -> None:
    pipeline = RAGPipeline()
    pipeline.load_corpus()

    # PRF expands relevant queries but refuses to amplify noise on out-of-domain queries
    resp_in = pipeline.query("How does PagedAttention work?", strategy="hybrid_rerank", query_transform="prf")
    assert resp_in.expanded_query is not None
    assert not resp_in.abstained

    transformer = QueryTransformer()
    assert transformer.expand_with_prf("completely unrelated xylophone", resp_in.retrieved_chunks) == "completely unrelated xylophone"

    # SQLite experiment tracker + standalone HTML report
    db_path = tmp_path / "runs.db"
    tracker = ExperimentTracker(db_path)
    runner = BenchmarkRunner(pipeline, tracker=tracker)
    samples = load_eval_dataset()[:8]
    results = runner.compare_strategies(
        samples=samples,
        strategies=["bm25", "hybrid_rerank"],
        top_k=4,
        log_run=True,
        tag="unit-test",
    )

    runs = tracker.list_runs(limit=10)
    assert len(runs) == 2
    assert all(r.tag == "unit-test" for r in runs)
    assert len(tracker.list_runs(strategy="hybrid_rerank")) == 1

    html_file = tmp_path / "report.html"
    html_str = generate_html_report(results, output_path=html_file)
    assert html_file.exists()
    assert "RAG Eval Studio" in html_str
    assert "hybrid_rerank" in html_str

    tracker.clear()
    assert tracker.list_runs() == []
