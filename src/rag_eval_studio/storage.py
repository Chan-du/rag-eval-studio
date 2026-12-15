"""Safe JSON + NumPy disk persistence for RAG indices (no pickle)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from rag_eval_studio.models import Chunk, Document


class IndexStore:
    """Persists indexed documents, chunks, metadata, and optional dense embeddings to disk."""

    @staticmethod
    def save(
        index_dir: Path,
        documents: list[Document],
        chunks: list[Chunk],
        embeddings: np.ndarray | None = None,
        extra_manifest: dict[str, Any] | None = None,
    ) -> Path:
        """Write documents, chunks, and optional embedding matrix to index_dir."""
        index_dir.mkdir(parents=True, exist_ok=True)

        docs_path = index_dir / "documents.json"
        chunks_path = index_dir / "chunks.json"
        manifest_path = index_dir / "manifest.json"
        emb_path = index_dir / "embeddings.npz"

        docs_path.write_text(
            json.dumps([d.model_dump() for d in documents], indent=2),
            encoding="utf-8",
        )
        chunks_path.write_text(
            json.dumps([c.model_dump() for c in chunks], indent=2),
            encoding="utf-8",
        )

        has_embeddings = embeddings is not None and embeddings.size > 0
        if has_embeddings and embeddings is not None:
            np.savez_compressed(emb_path, embeddings=embeddings.astype(np.float32))
        elif emb_path.exists():
            emb_path.unlink()

        manifest = {
            "version": "0.2.0",
            "saved_at": datetime.now(UTC).isoformat(),
            "num_documents": len(documents),
            "num_chunks": len(chunks),
            "has_embeddings": has_embeddings,
            **(extra_manifest or {}),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return index_dir

    @staticmethod
    def load(index_dir: Path) -> tuple[list[Document], list[Chunk], np.ndarray | None, dict[str, Any]]:
        """Load persisted documents, chunks, embeddings, and manifest from index_dir."""
        docs_path = index_dir / "documents.json"
        chunks_path = index_dir / "chunks.json"
        manifest_path = index_dir / "manifest.json"
        emb_path = index_dir / "embeddings.npz"

        if not docs_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(f"No saved index found at {index_dir}")

        documents = [
            Document.model_validate(item)
            for item in json.loads(docs_path.read_text(encoding="utf-8"))
        ]
        chunks = [
            Chunk.model_validate(item)
            for item in json.loads(chunks_path.read_text(encoding="utf-8"))
        ]
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.exists()
            else {}
        )
        embeddings: np.ndarray | None = None
        if emb_path.exists():
            with np.load(emb_path) as data:
                embeddings = data["embeddings"]

        return documents, chunks, embeddings, manifest
