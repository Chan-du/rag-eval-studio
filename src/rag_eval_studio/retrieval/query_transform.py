"""Query transformation: Pseudo-Relevance Feedback (PRF) expansion and HyDE generation."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from rag_eval_studio.models import QueryTransformMode, RetrievedChunk
from rag_eval_studio.retrieval.bm25 import tokenize

if TYPE_CHECKING:
    from rag_eval_studio.generation.llm import BaseLLMProvider

_HYDE_SYSTEM_PROMPT = (
    "Write a concise, factual 2-sentence technical excerpt that would answer the user's question. "
    "Use domain-standard terminology. Output only the passage."
)


class QueryTransformer:
    """Transforms user queries via local Pseudo-Relevance Feedback (PRF) or LLM-powered HyDE."""

    def __init__(self, llm: BaseLLMProvider | None = None) -> None:
        self.llm = llm

    def expand_with_prf(
        self,
        query: str,
        initial_hits: list[RetrievedChunk],
        max_expansion_terms: int = 5,
    ) -> str:
        """Pseudo-Relevance Feedback: mine salient domain terms from top initial hits.

        Only expands when the initial hits have meaningful lexical signal, preventing
        noise amplification on out-of-domain unanswerable queries.
        """
        if not initial_hits:
            return query

        q_terms = set(tokenize(query))
        if not q_terms:
            return query

        # Guardrail: only apply PRF when top hits share at least one term with the query
        top_text = " ".join(f"{h.chunk.title} {h.chunk.section} {h.chunk.text}" for h in initial_hits[:2])
        top_tokens = tokenize(top_text)
        if not (q_terms & set(top_tokens)):
            return query

        counts = Counter(tok for tok in top_tokens if tok not in q_terms and len(tok) >= 3)
        expansion = [term for term, _freq in counts.most_common(max_expansion_terms)]
        if not expansion:
            return query
        return f"{query} {' '.join(expansion)}"

    def expand_with_hyde(self, query: str) -> str:
        """Hypothetical Document Embeddings (HyDE): synthesize a hypothetical answer passage."""
        if self.llm is None or self.llm.provider_name == "local":
            return query
        try:
            hypothetical = self.llm.raw_complete(_HYDE_SYSTEM_PROMPT, query)
            return f"{query}\n{hypothetical}" if hypothetical else query
        except Exception:
            return query

    def transform(
        self,
        query: str,
        mode: QueryTransformMode,
        initial_hits: list[RetrievedChunk] | None = None,
    ) -> str:
        """Apply the requested query transformation mode."""
        if mode == "prf":
            return self.expand_with_prf(query, initial_hits or [])
        if mode == "hyde":
            return self.expand_with_hyde(query)
        return query
