"""Unit tests for multi-format loaders, frontmatter, section-aware chunking, and disk persistence."""

import io
from pathlib import Path

import pytest
from pypdf import PdfWriter

from rag_eval_studio.ingestion.chunker import (
    DocumentChunker,
    load_document_from_bytes,
    load_documents_from_directory,
)
from rag_eval_studio.models import Document
from rag_eval_studio.pipeline import RAGPipeline


def test_chunker_preserves_markdown_sections() -> None:
    doc = Document(
        doc_id="sample",
        title="Sample Doc",
        content=(
            "# Sample Doc\n\n"
            "## First Section\n"
            "Sentence one explains BM25. Sentence two explains inverted indices.\n\n"
            "## Second Section\n"
            "Sentence three explains dense vector search with cosine similarity."
        ),
        source="sample.md",
    )
    chunker = DocumentChunker(chunk_size=300, chunk_overlap=40)
    chunks = chunker.chunk_document(doc)

    assert len(chunks) == 2
    assert chunks[0].section == "First Section"
    assert chunks[1].section == "Second Section"
    assert chunks[0].chunk_id == "sample::chunk-000"
    assert chunks[1].doc_id == "sample"


def test_chunker_splits_long_section_with_overlap() -> None:
    long_body = " ".join(f"Sentence number {i} discusses hybrid retrieval." for i in range(20))
    doc = Document(doc_id="long", title="Long Doc", content=long_body)
    chunker = DocumentChunker(chunk_size=180, chunk_overlap=50)
    chunks = chunker.chunk_document(doc)

    assert len(chunks) >= 3
    assert all(len(c.text) <= 220 for c in chunks)


def test_chunker_validates_parameters() -> None:
    with pytest.raises(ValueError):
        DocumentChunker(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        DocumentChunker(chunk_size=100, chunk_overlap=100)


def test_load_multiformat_directory_and_frontmatter(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text(
        "---\ncategory: retrieval\n---\n# My Notes\n\nSome markdown content.",
        encoding="utf-8",
    )
    (tmp_path / "records.jsonl").write_text(
        '{"doc_id": "jl1", "title": "JSONL One", "content": "PagedAttention reduces fragmentation."}\n',
        encoding="utf-8",
    )
    (tmp_path / "metrics.csv").write_text(
        "metric,meaning\nTTFT,Time To First Token\nTPOT,Time Per Output Token\n",
        encoding="utf-8",
    )

    docs = load_documents_from_directory(tmp_path)
    by_id = {d.doc_id: d for d in docs}
    assert {"notes", "jl1", "metrics"}.issubset(by_id.keys())
    assert by_id["notes"].metadata["category"] == "retrieval"
    assert by_id["notes"].title == "My Notes"
    assert "TTFT" in by_id["metrics"].content


def test_load_pdf_bytes_and_unsupported_extension() -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    # Blank PDF yields empty extractable text cleanly without raising
    assert load_document_from_bytes("empty.pdf", buf.getvalue()) == []

    with pytest.raises(ValueError, match="Unsupported file format"):
        load_document_from_bytes("archive.zip", b"PK\x03\x04")


def test_pipeline_disk_persistence_roundtrip(tmp_path: Path) -> None:
    pipeline = RAGPipeline()
    pipeline.load_corpus()
    saved_dir = pipeline.save_index(tmp_path / "saved_index")
    assert (saved_dir / "documents.json").exists()
    assert (saved_dir / "chunks.json").exists()
    assert (saved_dir / "embeddings.npz").exists()

    restored = RAGPipeline()
    chunk_count = restored.load_index(saved_dir)
    assert chunk_count == len(pipeline.chunks)
    assert len(restored.documents) == len(pipeline.documents)

    resp = restored.query("How does PagedAttention work?", strategy="hybrid_rerank")
    assert not resp.abstained
    assert "pagedattention" in resp.answer.lower()
