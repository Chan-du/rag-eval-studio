"""Markdown-aware document loading and overlapping text chunking."""

from __future__ import annotations

import json
import re
from pathlib import Path

from rag_eval_studio.models import Chunk, Document

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class DocumentChunker:
    """Splits documents into overlapping chunks while preserving Markdown sections."""

    def __init__(self, chunk_size: int = 450, chunk_overlap: int = 80) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(self, document: Document) -> list[Chunk]:
        """Split a single Document into section-aware overlapping Chunks."""
        sections = self._split_into_sections(document.content, default_section=document.title)
        chunks: list[Chunk] = []
        chunk_idx = 0

        for section_title, section_body in sections:
            for text_piece in self._split_text(section_body):
                cleaned = text_piece.strip()
                if not cleaned:
                    continue
                chunks.append(
                    Chunk(
                        chunk_id=f"{document.doc_id}::chunk-{chunk_idx:03d}",
                        doc_id=document.doc_id,
                        title=document.title,
                        section=section_title,
                        text=cleaned,
                        chunk_index=chunk_idx,
                        metadata={
                            **document.metadata,
                            "source": document.source,
                            "char_count": len(cleaned),
                        },
                    )
                )
                chunk_idx += 1

        return chunks

    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        """Chunk a batch of documents."""
        all_chunks: list[Chunk] = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks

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

            # Handle single sentences longer than chunk_size gracefully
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
                # Carry trailing sentences up to chunk_overlap characters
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


def load_documents_from_directory(directory: Path) -> list[Document]:
    """Load all .md, .txt, and .json documents from a directory."""
    if not directory.exists():
        raise FileNotFoundError(f"Corpus directory not found: {directory}")

    documents: list[Document] = []
    for path in sorted(directory.iterdir()):
        if path.is_dir() or path.name.startswith("."):
            continue
        suffix = path.suffix.lower()
        if suffix in {".md", ".txt"}:
            raw_text = path.read_text(encoding="utf-8").strip()
            if not raw_text:
                continue
            title_match = re.match(r"^#\s+(.+)$", raw_text, re.MULTILINE)
            title = title_match.group(1).strip() if title_match else path.stem.replace("_", " ").title()
            documents.append(
                Document(
                    doc_id=path.stem,
                    title=title,
                    content=raw_text,
                    source=path.name,
                    metadata={"file_type": suffix.lstrip(".")},
                )
            )
        elif suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            items = payload if isinstance(payload, list) else [payload]
            for idx, item in enumerate(items):
                documents.append(
                    Document(
                        doc_id=item.get("doc_id", f"{path.stem}_{idx}"),
                        title=item.get("title", path.stem),
                        content=item["content"],
                        source=path.name,
                        metadata=item.get("metadata", {}),
                    )
                )

    return documents
