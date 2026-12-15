"""Multi-format document loading & 3 chunking strategies (fixed, section-aware, semantic)."""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from rag_eval_studio.models import Chunk, ChunkingStrategy, Document

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)

SUPPORTED_EXTENSIONS = frozenset(
    {".md", ".txt", ".pdf", ".json", ".jsonl", ".csv", ".py", ".sql", ".ts", ".js", ".yaml", ".yml"}
)


class DocumentChunker:
    """Splits documents using fixed-window, section-aware, or semantic-breakpoint chunking."""

    def __init__(
        self,
        chunk_size: int = 450,
        chunk_overlap: int = 80,
        strategy: ChunkingStrategy = "section",
        semantic_breakpoint_percentile: float = 30.0,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = strategy
        self.semantic_breakpoint_percentile = semantic_breakpoint_percentile

    def chunk_document(self, document: Document) -> list[Chunk]:
        """Split a single Document into Chunks according to the configured strategy."""
        if self.strategy == "fixed":
            return self._chunk_fixed(document)
        if self.strategy == "semantic":
            return self._chunk_semantic(document)
        return self._chunk_section_aware(document)

    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        """Chunk a batch of documents."""
        all_chunks: list[Chunk] = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks

    def _make_chunk(
        self,
        document: Document,
        section: str,
        text: str,
        idx: int,
    ) -> Chunk:
        cleaned = text.strip()
        return Chunk(
            chunk_id=f"{document.doc_id}::chunk-{idx:03d}",
            doc_id=document.doc_id,
            title=document.title,
            section=section,
            text=cleaned,
            chunk_index=idx,
            metadata={
                **document.metadata,
                "source": document.source,
                "chunking_strategy": self.strategy,
                "char_count": len(cleaned),
            },
        )

    def _chunk_fixed(self, document: Document) -> list[Chunk]:
        """Naive fixed-character sliding window chunking (useful baseline for ablations)."""
        text = re.sub(r"\s+", " ", document.content).strip()
        if not text:
            return []
        step = self.chunk_size - self.chunk_overlap
        chunks: list[Chunk] = []
        idx = 0
        for start in range(0, len(text), step):
            piece = text[start : start + self.chunk_size].strip()
            if not piece:
                continue
            chunks.append(self._make_chunk(document, document.title, piece, idx))
            idx += 1
            if start + self.chunk_size >= len(text):
                break
        return chunks

    def _chunk_section_aware(self, document: Document) -> list[Chunk]:
        """Preserve Markdown headings and split on sentence boundaries with overlap."""
        sections = self._split_into_sections(document.content, default_section=document.title)
        chunks: list[Chunk] = []
        chunk_idx = 0

        for section_title, section_body in sections:
            for text_piece in self._split_text(section_body):
                cleaned = text_piece.strip()
                if not cleaned:
                    continue
                chunks.append(self._make_chunk(document, section_title, cleaned, chunk_idx))
                chunk_idx += 1
        return chunks

    def _chunk_semantic(self, document: Document) -> list[Chunk]:
        """Detect topic shifts between adjacent sentences using TF-IDF cosine similarity drops."""
        sections = self._split_into_sections(document.content, default_section=document.title)
        chunks: list[Chunk] = []
        chunk_idx = 0

        for section_title, section_body in sections:
            sentences = [
                s.strip()
                for s in _SENTENCE_SPLIT_RE.split(re.sub(r"\n{2,}", " ", section_body).strip())
                if s.strip()
            ]
            if len(sentences) <= 2 or len(section_body) <= self.chunk_size:
                if section_body.strip():
                    chunks.append(self._make_chunk(document, section_title, section_body, chunk_idx))
                    chunk_idx += 1
                continue

            vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
            try:
                sent_vecs = normalize(vectorizer.fit_transform(sentences).toarray(), norm="l2")
                adjacent_sims = [
                    float(np.dot(sent_vecs[i], sent_vecs[i + 1]))
                    for i in range(len(sentences) - 1)
                ]
                threshold = float(
                    np.percentile(adjacent_sims, self.semantic_breakpoint_percentile)
                )
            except ValueError:
                adjacent_sims = [1.0] * (len(sentences) - 1)
                threshold = -1.0

            current: list[str] = [sentences[0]]
            current_len = len(sentences[0])

            for i, sent in enumerate(sentences[1:]):
                sim = adjacent_sims[i]
                projected = current_len + len(sent) + 1
                topic_shift = sim <= threshold and current_len >= int(self.chunk_size * 0.45)
                if (topic_shift or projected > self.chunk_size) and current:
                    chunks.append(
                        self._make_chunk(document, section_title, " ".join(current), chunk_idx)
                    )
                    chunk_idx += 1
                    # Keep last sentence as light semantic overlap if within budget
                    if self.chunk_overlap > 0 and len(current[-1]) <= self.chunk_overlap:
                        current = [current[-1], sent]
                    else:
                        current = [sent]
                    current_len = sum(len(s) for s in current) + max(0, len(current) - 1)
                else:
                    current.append(sent)
                    current_len = projected

            if current:
                chunks.append(
                    self._make_chunk(document, section_title, " ".join(current), chunk_idx)
                )
                chunk_idx += 1

        return chunks

    def _split_into_sections(self, content: str, default_section: str) -> list[tuple[str, str]]:
        """Group Markdown content by headings so chunks retain structural context."""
        matches = list(_HEADING_RE.finditer(content))
        if not matches:
            return [(default_section, content)]

        sections: list[tuple[str, str]] = []
        preamble = content[: matches[0].start()].strip()
        if preamble:
            sections.append((default_section, preamble))

        for idx, match in enumerate(matches):
            heading = match.group(2).strip()
            start = match.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(content)
            body = content[start:end].strip()
            if body:
                sections.append((heading, body))

        return sections

    def _split_text(self, text: str) -> list[str]:
        """Split text on sentence boundaries with character-level overlap."""
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if len(text) <= self.chunk_size:
            return [text]

        sentences = _SENTENCE_SPLIT_RE.split(text)
        pieces: list[str] = []
        current: list[str] = []
        current_len = 0

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            if len(sentence) > self.chunk_size:
                if current:
                    pieces.append(" ".join(current))
                    current = []
                    current_len = 0
                step = self.chunk_size - self.chunk_overlap
                for i in range(0, len(sentence), step):
                    pieces.append(sentence[i : i + self.chunk_size])
                continue

            projected = current_len + len(sentence) + (1 if current else 0)
            if projected > self.chunk_size and current:
                pieces.append(" ".join(current))
                overlap_sentences: list[str] = []
                overlap_len = 0
                for prev in reversed(current):
                    if overlap_len + len(prev) + 1 <= self.chunk_overlap:
                        overlap_sentences.insert(0, prev)
                        overlap_len += len(prev) + 1
                    else:
                        break
                current = overlap_sentences
                current_len = sum(len(s) for s in current) + max(0, len(current) - 1)

            current.append(sentence)
            current_len += len(sentence) + (1 if len(current) > 1 else 0)

        if current:
            pieces.append(" ".join(current))

        return pieces


def _parse_frontmatter(raw_text: str) -> tuple[dict[str, Any], str]:
    """Parse lightweight key: value YAML frontmatter from Markdown files."""
    match = _FRONTMATTER_RE.match(raw_text)
    if not match:
        return {}, raw_text
    meta: dict[str, Any] = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, val = line.split(":", 1)
            meta[key.strip().lower()] = val.strip().strip('"').strip("'")
    return meta, raw_text[match.end() :].strip()


def _extract_pdf_text(data: bytes) -> tuple[str, int]:
    """Extract text page-by-page from PDF bytes."""
    reader = PdfReader(io.BytesIO(data))
    pages: list[str] = []
    for page_num, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            pages.append(f"## Page {page_num}\n{extracted}")
    return "\n\n".join(pages), len(reader.pages)


def load_document_from_bytes(
    filename: str,
    data: bytes,
    base_metadata: dict[str, Any] | None = None,
) -> list[Document]:
    """Parse an uploaded or in-memory file into one or more Documents."""
    path = Path(filename)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    meta: dict[str, Any] = {"file_type": suffix.lstrip("."), **(base_metadata or {})}
    stem = path.stem

    if suffix == ".pdf":
        content, page_count = _extract_pdf_text(data)
        if not content.strip():
            return []
        meta["pages"] = page_count
        return [
            Document(
                doc_id=stem,
                title=stem.replace("_", " ").replace("-", " ").title(),
                content=content,
                source=path.name,
                metadata=meta,
            )
        ]

    raw_text = data.decode("utf-8", errors="replace").strip()
    if not raw_text:
        return []

    if suffix == ".json":
        payload = json.loads(raw_text)
        items = payload if isinstance(payload, list) else [payload]
        docs: list[Document] = []
        for idx, item in enumerate(items):
            if not isinstance(item, dict) or not item.get("content"):
                continue
            docs.append(
                Document(
                    doc_id=str(item.get("doc_id", f"{stem}_{idx}")),
                    title=str(item.get("title", stem)),
                    content=str(item["content"]),
                    source=path.name,
                    metadata={**meta, **item.get("metadata", {})},
                )
            )
        return docs

    if suffix == ".jsonl":
        docs = []
        for idx, line in enumerate(raw_text.splitlines()):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if isinstance(item, dict) and item.get("content"):
                docs.append(
                    Document(
                        doc_id=str(item.get("doc_id", f"{stem}_{idx}")),
                        title=str(item.get("title", f"{stem} #{idx}")),
                        content=str(item["content"]),
                        source=path.name,
                        metadata={**meta, **item.get("metadata", {})},
                    )
                )
        return docs

    if suffix == ".csv":
        reader = csv.DictReader(io.StringIO(raw_text))
        rows_text: list[str] = []
        for idx, row in enumerate(reader, start=1):
            row_desc = "; ".join(f"{k}: {v}" for k, v in row.items() if v is not None and str(v).strip())
            if row_desc:
                rows_text.append(f"Row {idx} — {row_desc}.")
        if not rows_text:
            return []
        return [
            Document(
                doc_id=stem,
                title=stem.replace("_", " ").title(),
                content="\n".join(rows_text),
                source=path.name,
                metadata={**meta, "rows": len(rows_text)},
            )
        ]

    frontmatter, body = _parse_frontmatter(raw_text) if suffix == ".md" else ({}, raw_text)
    merged_meta = {**meta, **frontmatter}
    title_match = re.match(r"^#\s+(.+)$", body, re.MULTILINE)
    title = (
        merged_meta.pop("title", None)
        or (title_match.group(1).strip() if title_match else stem.replace("_", " ").replace("-", " ").title())
    )
    return [
        Document(
            doc_id=stem,
            title=str(title),
            content=body,
            source=path.name,
            metadata=merged_meta,
        )
    ]


def load_document_from_file(path: Path, category: str | None = None) -> list[Document]:
    """Load one or more Documents from a single supported file on disk."""
    base_meta = {"category": category} if category else {}
    return load_document_from_bytes(path.name, path.read_bytes(), base_metadata=base_meta)


def load_documents_from_directory(directory: Path, recursive: bool = True) -> list[Document]:
    """Load all supported documents from a directory (optionally walking subdirectories)."""
    if not directory.exists():
        raise FileNotFoundError(f"Corpus directory not found: {directory}")

    if directory.is_file():
        return load_document_from_file(directory)

    documents: list[Document] = []
    iterator = sorted(directory.rglob("*")) if recursive else sorted(directory.iterdir())
    for path in iterator:
        if not path.is_file() or any(part.startswith(".") for part in path.relative_to(directory).parts):
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        rel_parent = path.relative_to(directory).parent
        category = str(rel_parent) if str(rel_parent) != "." else None
        documents.extend(load_document_from_file(path, category=category))

    return documents
