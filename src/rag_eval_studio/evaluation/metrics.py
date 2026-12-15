"""Information retrieval (IR), grounded generation, citation attribution, and failure-diagnosis metrics."""

from __future__ import annotations

import math
import re

from rag_eval_studio.models import RetrievedChunk
from rag_eval_studio.retrieval.bm25 import tokenize

_CITATION_RE = re.compile(r"\[(\d+)\]")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def hit_rate_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str]) -> float:
    """1.0 if at least one relevant document appears in top-K, else 0.0."""
    if not relevant_doc_ids:
        return 0.0
    return 1.0 if (set(retrieved_doc_ids) & set(relevant_doc_ids)) else 0.0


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
    """Sentence-level groundedness: mean per-sentence token support against retrieved context."""
    cleaned_answer = _CITATION_RE.sub("", answer).strip()
    if not cleaned_answer or not retrieved_chunks:
        return 0.0

    context_terms: set[str] = set()
    for rc in retrieved_chunks:
        context_terms.update(tokenize(f"{rc.chunk.title} {rc.chunk.section} {rc.chunk.text}"))
    if not context_terms:
        return 0.0

    sentences = [s.strip() for s in _SENTENCE_RE.split(cleaned_answer) if s.strip()]
    if not sentences:
        return 0.0

    sent_scores: list[float] = []
    for sent in sentences:
        sent_terms = set(tokenize(sent))
        if not sent_terms:
            continue
        sent_scores.append(len(sent_terms & context_terms) / len(sent_terms))

    return round(sum(sent_scores) / len(sent_scores), 4) if sent_scores else 0.0


def citation_attribution_score(answer: str, retrieved_chunks: list[RetrievedChunk]) -> float:
    """Verifies that each cited sentence is specifically supported by the chunk(s) it cites.

    Detects misattributed citations (e.g. citing [2] for a claim that actually came from [1]).
    """
    if not answer.strip() or not retrieved_chunks:
        return 0.0

    chunk_vocab = {
        idx: set(tokenize(f"{rc.chunk.title} {rc.chunk.section} {rc.chunk.text}"))
        for idx, rc in enumerate(retrieved_chunks, start=1)
    }

    # Split into sentence-like segments keeping trailing citations attached
    segments = [s.strip() for s in re.split(r"(?<=[.!?\]])\s+(?=[A-Z0-9])", answer.strip()) if s.strip()]
    scores: list[float] = []

    for seg in segments:
        cited_ids = [int(m) for m in _CITATION_RE.findall(seg)]
        if not cited_ids:
            continue
        claim_terms = set(tokenize(_CITATION_RE.sub("", seg)))
        if not claim_terms:
            continue
        cited_vocab: set[str] = set()
        for cid in cited_ids:
            cited_vocab.update(chunk_vocab.get(cid, set()))
        if not cited_vocab:
            scores.append(0.0)
        else:
            scores.append(len(claim_terms & cited_vocab) / len(claim_terms))

    return round(sum(scores) / len(scores), 4) if scores else 0.0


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


def rouge_l_score(answer: str, reference_answer: str) -> float:
    """ROUGE-L F1 score via Longest Common Subsequence over normalized tokens."""
    hyp = tokenize(_CITATION_RE.sub("", answer))
    ref = tokenize(reference_answer)
    if not hyp or not ref:
        return 0.0

    m, n = len(ref), len(hyp)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        ref_tok = ref[i - 1]
        for j in range(1, n + 1):
            if ref_tok == hyp[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr

    lcs = prev[n]
    if lcs == 0:
        return 0.0
    prec = lcs / n
    rec = lcs / m
    return round((2 * prec * rec) / (prec + rec), 4)


def citation_precision_score(answer: str, num_chunks: int) -> float:
    """Fraction of inline citations [i] that reference valid retrieved chunks."""
    cited = [int(m) for m in _CITATION_RE.findall(answer)]
    if not cited:
        return 0.0
    valid = sum(1 for idx in cited if 1 <= idx <= num_chunks)
    return round(valid / len(cited), 4)


def diagnose_failure_mode(
    unanswerable: bool,
    abstained: bool,
    recall: float,
    faithfulness: float,
) -> str:
    """Categorize a sample's primary failure mode for actionable RAG debugging."""
    if unanswerable:
        return "ok" if abstained else "hallucinated_unanswerable"
    if abstained:
        return "false_abstention"
    if recall == 0.0:
        return "retrieval_miss"
    if recall < 1.0:
        return "partial_recall"
    if faithfulness < 0.7:
        return "low_faithfulness"
    return "ok"
