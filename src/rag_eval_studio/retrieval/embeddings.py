"""Pluggable embedding providers (Local TF-IDF+SVD, OpenAI, Google Gemini, Ollama)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import httpx
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from rag_eval_studio.config import Settings


class BaseEmbedder(ABC):
    """Abstract interface for dense text embedding models."""

    provider_name: str = "base"
    model_name: str = "unknown"

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return an L2-normalized float32 matrix of shape (N, D)."""

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Return an L2-normalized float32 vector of shape (D,)."""


class LocalTFIDFSVDEmbedder(BaseEmbedder):
    """Zero-API-key dense semantic embedder combining word+subword TF-IDF with LSA (SVD)."""

    provider_name = "local"
    model_name = "tfidf-svd-lsa"

    def __init__(self, n_components: int = 128) -> None:
        self.n_components = n_components
        self._vectorizer: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
            min_df=1,
            max_features=8192,
        )
        tfidf_matrix = self._vectorizer.fit_transform(texts)
        max_dim = min(tfidf_matrix.shape[0] - 1, tfidf_matrix.shape[1] - 1)
        if max_dim >= 2:
            dims = min(self.n_components, max_dim)
            self._svd = TruncatedSVD(n_components=dims, random_state=42)
            dense = self._svd.fit_transform(tfidf_matrix)
        else:
            self._svd = None
            dense = tfidf_matrix.toarray()
        return normalize(dense.astype(np.float32), norm="l2")

    def embed_query(self, query: str) -> np.ndarray:
        if self._vectorizer is None:
            raise RuntimeError("LocalTFIDFSVDEmbedder must embed documents before embedding queries.")
        q_tfidf = self._vectorizer.transform([query])
        q_dense = self._svd.transform(q_tfidf) if self._svd is not None else q_tfidf.toarray()
        return normalize(q_dense.astype(np.float32), norm="l2")[0]


class OpenAIEmbedder(BaseEmbedder):
    """OpenAI Embeddings API provider via httpx."""

    provider_name = "openai"

    def __init__(self, api_key: str, model: str = "text-embedding-3-small") -> None:
        self.api_key = api_key
        self.model_name = model

    def _call(self, texts: list[str]) -> np.ndarray:
        response = httpx.post(
            "https://api.openai.com/v1/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model_name, "input": texts},
            timeout=45.0,
        )
        response.raise_for_status()
        data = sorted(response.json()["data"], key=lambda item: item["index"])
        vectors = np.asarray([item["embedding"] for item in data], dtype=np.float32)
        return normalize(vectors, norm="l2")

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._call(texts) if texts else np.empty((0, 0), dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._call([query])[0]


class GeminiEmbedder(BaseEmbedder):
    """Google Gemini Embeddings REST API provider via httpx."""

    provider_name = "gemini"

    def __init__(self, api_key: str, model: str = "text-embedding-004") -> None:
        self.api_key = api_key
        self.model_name = model

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:batchEmbedContents?key={self.api_key}"
        )
        requests_payload = [
            {
                "model": f"models/{self.model_name}",
                "content": {"parts": [{"text": text}]},
            }
            for text in texts
        ]
        response = httpx.post(url, json={"requests": requests_payload}, timeout=45.0)
        response.raise_for_status()
        vectors = np.asarray(
            [item["values"] for item in response.json()["embeddings"]],
            dtype=np.float32,
        )
        return normalize(vectors, norm="l2")

    def embed_query(self, query: str) -> np.ndarray:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:embedContent?key={self.api_key}"
        )
        response = httpx.post(
            url,
            json={"content": {"parts": [{"text": query}]}},
            timeout=30.0,
        )
        response.raise_for_status()
        vec = np.asarray([response.json()["embedding"]["values"]], dtype=np.float32)
        return normalize(vec, norm="l2")[0]


class OllamaEmbedder(BaseEmbedder):
    """Local Ollama embedding provider (e.g. nomic-embed-text, mxbai-embed-large)."""

    provider_name = "ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "nomic-embed-text",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model

    def _call(self, texts: list[str]) -> np.ndarray:
        response = httpx.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model_name, "input": texts},
            timeout=60.0,
        )
        response.raise_for_status()
        vectors = np.asarray(response.json()["embeddings"], dtype=np.float32)
        return normalize(vectors, norm="l2")

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._call(texts) if texts else np.empty((0, 0), dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._call([query])[0]


def build_embedder(cfg: Settings) -> BaseEmbedder:
    """Instantiate the configured embedding provider with automatic local fallback."""
    if cfg.embedding_provider == "openai" and cfg.openai_api_key:
        return OpenAIEmbedder(api_key=cfg.openai_api_key, model=cfg.openai_embedding_model)
    if cfg.embedding_provider == "gemini" and cfg.gemini_api_key:
        return GeminiEmbedder(api_key=cfg.gemini_api_key, model=cfg.gemini_embedding_model)
    if cfg.embedding_provider == "ollama":
        return OllamaEmbedder(base_url=cfg.ollama_base_url, model=cfg.ollama_embedding_model)
    return LocalTFIDFSVDEmbedder()
