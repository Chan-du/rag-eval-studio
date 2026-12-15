"""Unit tests for section-aware document chunking and corpus loading."""

from pathlib import Path

import pytest

from rag_eval_studio.ingestion.chunker import DocumentChunker, load_documents_from_directory
from rag_eval_studio.models import Document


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


def test_load_documents_from_directory(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("# My Notes\n\nSome markdown content.", encoding="utf-8")
    (tmp_path / "plain.txt").write_text("Plain text document body.", encoding="utf-8")

    docs = load_documents_from_directory(tmp_path)
    assert len(docs) == 2
    ids = {d.doc_id for d in docs}
    assert ids == {"notes", "plain"}
    notes_doc = next(d for d in docs if d.doc_id == "notes")
    assert notes_doc.title == "My Notes"
