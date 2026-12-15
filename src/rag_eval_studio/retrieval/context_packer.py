"""Context packing: near-duplicate chunk pruning, token budgets, and Lost-in-the-Middle ordering."""

from __future__ import annotations

from rag_eval_studio.models import RetrievedChunk
from rag_eval_studio.retrieval.bm25 import tokenize


def _jaccard_similarity(text_a: str, text_b: str) -> float:
    set_a = set(tokenize(text_a))
    set_b = set(tokenize(text_b))
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def _estimate_tokens(text: str) -> int:
    # Fast BPE approximation (~1.3 tokens per whitespace-separated word)
    return max(1, int(len(text.split()) * 1.3))


class ContextPacker:
    """Prepares retrieved chunks for optimal LLM grounding within a strict token budget."""

    def __init__(
        self,
        max_context_tokens: int = 1800,
        dedup_threshold: float = 0.82,
        lost_in_middle: bool = False,
    ) -> None:
        self.max_context_tokens = max_context_tokens
        self.dedup_threshold = dedup_threshold
        self.lost_in_middle = lost_in_middle

    def pack(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Deduplicate near-identical chunks, enforce token budget, and optionally reorder."""
        selected: list[RetrievedChunk] = []
        used_tokens = 0

        for candidate in chunks:
            if any(
                _jaccard_similarity(candidate.chunk.text, kept.chunk.text) >= self.dedup_threshold
                for kept in selected
            ):
                continue

            est = _estimate_tokens(f"{candidate.chunk.title} {candidate.chunk.section} {candidate.chunk.text}")
            if selected and (used_tokens + est) > self.max_context_tokens:
                continue

            selected.append(candidate)
            used_tokens += est

        if self.lost_in_middle and len(selected) >= 3:
            selected = self._reorder_lost_in_middle(selected)

        return [
            rc.model_copy(update={"rank": rank})
            for rank, rc in enumerate(selected, start=1)
        ]

    @staticmethod
    def _reorder_lost_in_middle(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Place top-ranked chunks at the start and end of context (Liu et al. 2023)."""
        front: list[RetrievedChunk] = []
        back: list[RetrievedChunk] = []
        for idx, rc in enumerate(chunks):
            if idx % 2 == 0:
                front.append(rc)
            else:
                back.insert(0, rc)
        return front + back
