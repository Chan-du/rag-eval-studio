"""Thread-safe LRU + TTL query cache with hit-rate telemetry."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from typing import Any

from rag_eval_studio.models import RAGResponse


class QueryCache:
    """In-memory LRU cache with TTL expiration for deterministic RAG responses."""

    def __init__(self, max_size: int = 256, ttl_seconds: int = 300) -> None:
        self.max_size = max(1, max_size)
        self.ttl_seconds = max(1, ttl_seconds)
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[float, RAGResponse]] = OrderedDict()
        self._hits = 0
        self._misses = 0

    @staticmethod
    def make_key(
        query: str,
        strategy: str,
        top_k: int,
        alpha: float | None,
        rrf_k: int | None,
        filters: dict[str, str] | None,
        query_transform: str,
    ) -> str:
        payload = {
            "q": " ".join(query.strip().lower().split()),
            "strategy": strategy,
            "top_k": top_k,
            "alpha": alpha,
            "rrf_k": rrf_k,
            "filters": sorted((filters or {}).items()),
            "qt": query_transform,
        }
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def get(self, key: str) -> RAGResponse | None:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return None
            expires_at, response = entry
            if now > expires_at:
                del self._store[key]
                self._misses += 1
                return None
            self._store.move_to_end(key)
            self._hits += 1
            return response.model_copy(
                update={
                    "cache_hit": True,
                    "retrieval_latency_ms": 0.0,
                    "generation_latency_ms": 0.0,
                    "total_latency_ms": 0.05,
                }
            )

    def put(self, key: str, response: RAGResponse) -> None:
        expires_at = time.monotonic() + self.ttl_seconds
        with self._lock:
            self._store[key] = (expires_at, response)
            self._store.move_to_end(key)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "size": len(self._store),
                "max_size": self.max_size,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 4) if total > 0 else 0.0,
            }
