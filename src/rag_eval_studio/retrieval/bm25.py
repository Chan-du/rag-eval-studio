"""BM25+ lexical retriever implemented with pure Python & NumPy."""

from __future__ import annotations

import math
import re
from collections import Counter

from rag_eval_studio.models import Chunk, RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "have", "in", "is", "it", "of", "on", "or", "that", "the",
        "to", "was", "were", "will", "with", "what", "how", "why", "when",
        "which", "do", "does", "can", "into", "this", "these", "those",
    }
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer with light stopword filtering."""
    tokens = _TOKEN_RE.findall(text.lower())
    filtered = [tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1]
    return filtered or tokens


class BM25Retriever:
    """Okapi BM25+ retriever over indexed text chunks."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, delta: float = 0.5) -> None:
        self.k1 = k1
        self.b = b
        self.delta = delta
        self._chunks: list[Chunk] = []
        self._term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._avg_dl: float = 0.0
        self._idf: dict[str, float] = {}

    def index(self, chunks: list[Chunk]) -> None:
        """Build inverted statistics for the provided chunks."""
        self._chunks = list(chunks)
        self._term_freqs = []
        self._doc_lengths = []
        doc_freq: Counter[str] = Counter()

        for chunk in self._chunks:
            # Include title and section so heading terms boost exact lexical matches
            combined = f"{chunk.title} {chunk.section} {chunk.text}"
            tokens = tokenize(combined)
            tf = Counter(tokens)
            self._term_freqs.append(tf)
            self._doc_lengths.append(len(tokens))
            for term in tf:
                doc_freq[term] += 1

        n_docs = len(self._chunks)
        self._avg_dl = (sum(self._doc_lengths) / n_docs) if n_docs else 0.0
        self._idf = {
            term: math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for term, df in doc_freq.items()
        }

    def retrieve(self, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        """Return top_k chunks ranked by BM25+ score."""
        if not self._chunks or top_k <= 0:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores: list[tuple[int, float]] = []
        for idx, tf in enumerate(self._term_freqs):
            dl = self._doc_lengths[idx]
            norm = 1.0 - self.b + self.b * (dl / self._avg_dl) if self._avg_dl > 0 else 1.0
            score = 0.0
            for term in query_tokens:
                if term not in tf:
                    continue
                freq = tf[term]
                idf = self._idf.get(term, 0.0)
                score += idf * (((freq * (self.k1 + 1.0)) / (freq + self.k1 * norm)) + self.delta)
            if score > 0.0:
                scores.append((idx, score))

        scores.sort(key=lambda item: item[1], reverse=True)
        return [
            RetrievedChunk(
                chunk=self._chunks[idx],
                score=round(score, 6),
                rank=rank,
                retriever="bm25",
            )
            for rank, (idx, score) in enumerate(scores[:top_k], start=1)
        ]
