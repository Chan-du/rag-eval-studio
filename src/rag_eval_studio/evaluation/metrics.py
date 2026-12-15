"""Information retrieval (IR) and grounded generation evaluation metrics."""

from __future__ import annotations

import math
import re

from rag_eval_studio.models import RetrievedChunk
from rag_eval_studio.retrieval.bm25 import tokenize

_CITATION_RE = re.compile(r"\[(\d+)\]")


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def recall_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str]) -> float:
    """Fraction of relevant documents captured in the top-K retrieved results."""
    relevant = set(relevant_doc_ids)
    if not relevant:
        return 0.0
    retrieved = set(retrieved_doc_ids)
    return round(len(retrieved & relevant) / len(relevant), 4)


def precision_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str]) -> float:
    """Fraction of retrieved unique documents that are relevant."""
    unique_retrieved = _dedupe_preserve_order(retrieved_doc_ids)
    if not unique_retrieved:
        return 0.0
    relevant = set(relevant_doc_ids)
    hits = sum(1 for doc_id in unique_retrieved if doc_id in relevant)
    return round(hits / len(unique_retrieved), 4)


def mean_reciprocal_rank(retrieved_doc_ids: list[str], relevant_doc_ids: list[str]) -> float:
    """Reciprocal rank of the first relevant document in the ranked list."""
    relevant = set(relevant_doc_ids)
    for rank, doc_id in enumerate(_dedupe_preserve_order(retrieved_doc_ids), start=1):
        if doc_id in relevant:
            return round(1.0 / rank, 4)
    return 0.0


def ndcg_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str]) -> float:
    """Normalized Discounted Cumulative Gain (binary relevance) at K."""
    relevant = set(relevant_doc_ids)
    if not relevant:
        return 0.0

    unique_retrieved = _dedupe_preserve_order(retrieved_doc_ids)
    dcg = 0.0
    for rank, doc_id in enumerate(unique_retrieved, start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(relevant), len(unique_retrieved))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return round(dcg / idcg, 4) if idcg > 0 else 0.0


def faithfulness_score(answer: str, retrieved_chunks: list[RetrievedChunk]) -> float:
    """Lexical groundedness: proportion of answer content terms supported by context."""
    cleaned_answer = _CITATION_RE.sub("", answer)
    answer_terms = set(tokenize(cleaned_answer))
    if not answer_terms:
        return 0.0

    context_terms: set[str] = set()
    for rc in retrieved_chunks:
        context_terms.update(tokenize(f"{rc.chunk.title} {rc.chunk.section} {rc.chunk.text}"))

    if not context_terms:
        return 0.0

    grounded = answer_terms & context_terms
    return round(len(grounded) / len(answer_terms), 4)


def answer_relevance_score(answer: str, reference_answer: str) -> float:
    """Token-level F1 overlap between generated answer and reference answer."""
    ans_tokens = set(tokenize(_CITATION_RE.sub("", answer)))
    ref_tokens = set(tokenize(reference_answer))
    if not ans_tokens or not ref_tokens:
        return 0.0

    overlap = len(ans_tokens & ref_tokens)
    if overlap == 0:
        return 0.0
    precision = overlap / len(ans_tokens)
    recall = overlap / len(ref_tokens)
    return round((2 * precision * recall) / (precision + recall), 4)


def citation_precision_score(answer: str, num_chunks: int) -> float:
    """Fraction of inline citations [i] that reference valid retrieved chunks."""
    cited = [int(m) for m in _CITATION_RE.findall(answer)]
    if not cited:
        return 0.0
    valid = sum(1 for idx in cited if 1 <= idx <= num_chunks)
    return round(valid / len(cited), 4)
