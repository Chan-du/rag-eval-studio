"""Grounded RAG generation with inline citations, abstention detection, and pluggable providers."""

from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod

import httpx

from rag_eval_studio.config import Settings
from rag_eval_studio.models import Citation, GenerationResult, RetrievedChunk
from rag_eval_studio.retrieval.bm25 import tokenize

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

GROUNDED_SYSTEM_PROMPT = (
    "You are a precise AI engineering assistant. Answer the user's question using ONLY "
    "the numbered context snippets below. Cite every factual claim inline using square "
    "brackets like [1] or [2]. If the context does not contain enough information to answer "
    "the question, respond with: 'Insufficient context in the knowledge base to answer this question.'"
)

_ABSTENTION_MARKERS = (
    "insufficient context",
    "does not contain enough information",
    "cannot answer this question",
    "could not find relevant context",
    "not mentioned in the provided context",
    "not enough information",
)


def detect_abstention(answer: str) -> bool:
    """Detect whether an LLM response abstained due to insufficient context."""
    lowered = answer.lower()
    return any(marker in lowered for marker in _ABSTENTION_MARKERS)


def _format_context_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    context_blocks = [
        f"[{idx}] ({rc.chunk.title} — {rc.chunk.section}):\n{rc.chunk.text}"
        for idx, rc in enumerate(chunks, start=1)
    ]
    joined = "\n\n".join(context_blocks)
    return f"Context:\n{joined}\n\nQuestion: {query}\n\nGrounded Answer:"


def _build_citations(chunks: list[RetrievedChunk], answer: str) -> list[Citation]:
    cited_indices = {int(m) for m in re.findall(r"\[(\d+)\]", answer)}
    citations: list[Citation] = []
    for idx, rc in enumerate(chunks, start=1):
        if cited_indices and idx not in cited_indices:
            continue
        snippet = rc.chunk.text[:220].strip()
        if len(rc.chunk.text) > 220:
            snippet += "..."
        citations.append(
            Citation(
                index=idx,
                chunk_id=rc.chunk.chunk_id,
                doc_id=rc.chunk.doc_id,
                title=rc.chunk.title,
                section=rc.chunk.section,
                snippet=snippet,
            )
        )
    return citations


class BaseLLMProvider(ABC):
    """Abstract interface for grounded RAG text generation."""

    provider_name: str = "base"
    model_name: str = "unknown"

    @abstractmethod
    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        """Generate a grounded answer with inline citations from retrieved chunks."""

    def raw_complete(self, system_prompt: str, user_prompt: str) -> str:
        """Optional plain text completion helper used by LLM-as-a-Judge and synthetic eval."""
        raise NotImplementedError(f"{self.provider_name} does not implement raw_complete")


class LocalGroundedLLM(BaseLLMProvider):
    """Deterministic, zero-API-key extractive synthesizer with strict inline citations and abstention.

    Selects the highest-signal sentences across retrieved chunks based on query-term overlap
    and retrieval rank. Abstains cleanly when retrieved chunks lack sufficient overlap with
    the user's question, preventing hallucinated answers on out-of-domain queries.
    """

    provider_name = "local"
    model_name = "extractive-grounded-v2"

    def __init__(self, min_term_overlap: float = 0.14) -> None:
        self.min_term_overlap = min_term_overlap

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        start = time.perf_counter()
        if not chunks:
            elapsed = (time.perf_counter() - start) * 1000
            return GenerationResult(
                answer="Insufficient context in the knowledge base to answer this question.",
                citations=[],
                provider=self.provider_name,
                model=self.model_name,
                abstained=True,
                latency_ms=round(elapsed, 2),
            )

        query_terms = set(tokenize(query))
        all_context_terms: set[str] = set()
        for rc in chunks:
            all_context_terms.update(tokenize(f"{rc.chunk.title} {rc.chunk.section} {rc.chunk.text}"))

        global_overlap = len(query_terms & all_context_terms) / max(len(query_terms), 1)
        if global_overlap < self.min_term_overlap:
            elapsed = (time.perf_counter() - start) * 1000
            return GenerationResult(
                answer="Insufficient context in the knowledge base to answer this question.",
                citations=[],
                provider=self.provider_name,
                model=self.model_name,
                abstained=True,
                prompt_tokens=sum(len(rc.chunk.text.split()) for rc in chunks),
                completion_tokens=11,
                latency_ms=round(elapsed, 2),
            )

        scored_sentences: list[tuple[float, float, int, str]] = []
        for idx, rc in enumerate(chunks, start=1):
            heading_terms = set(tokenize(f"{rc.chunk.title} {rc.chunk.section}"))
            sentences = _SENTENCE_RE.split(rc.chunk.text.strip())
            for sentence in sentences:
                clean = sentence.strip()
                if len(clean) < 25:
                    continue
                sent_terms = set(tokenize(clean))
                direct_overlap = len(query_terms & sent_terms) / max(len(query_terms), 1)
                enriched_overlap = len(query_terms & (sent_terms | heading_terms)) / max(
                    len(query_terms), 1
                )
                rank_bonus = 1.0 / (idx + 1.0)
                score = (0.55 * direct_overlap) + (0.25 * enriched_overlap) + (0.20 * rank_bonus)
                scored_sentences.append((score, enriched_overlap, idx, clean))

        scored_sentences.sort(key=lambda item: item[0], reverse=True)

        selected: list[str] = []
        seen_normalized: set[str] = set()
        used_chunk_indices: set[int] = set()
        for _score, overlap, idx, sentence in scored_sentences:
            if overlap <= 0.0 and selected:
                continue
            norm = sentence.lower()[:80]
            if norm in seen_normalized:
                continue
            # Prefer diversity across chunks for multi-doc synthesis when possible
            if len(selected) == 1 and idx in used_chunk_indices and len(scored_sentences) > 2:
                alt = next(
                    (
                        item
                        for item in scored_sentences
                        if item[2] not in used_chunk_indices
                        and item[1] >= 0.15
                        and item[3].lower()[:80] not in seen_normalized
                    ),
                    None,
                )
                if alt is not None:
                    _, _, idx, sentence = alt
                    norm = sentence.lower()[:80]

            seen_normalized.add(norm)
            used_chunk_indices.add(idx)
            ending = "" if sentence.endswith((".", "!", "?")) else "."
            selected.append(f"{sentence}{ending} [{idx}]")
            if len(selected) >= 3:
                break

        if not selected:
            fallback = chunks[0].chunk.text[:280].strip()
            answer = f"{fallback} [1]"
        else:
            answer = " ".join(selected)

        citations = _build_citations(chunks, answer)
        elapsed = (time.perf_counter() - start) * 1000
        return GenerationResult(
            answer=answer,
            citations=citations,
            provider=self.provider_name,
            model=self.model_name,
            abstained=False,
            prompt_tokens=sum(len(rc.chunk.text.split()) for rc in chunks),
            completion_tokens=len(answer.split()),
            latency_ms=round(elapsed, 2),
        )


class OpenAIProvider(BaseLLMProvider):
    """OpenAI Chat Completions provider via httpx."""

    provider_name = "openai"

    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        self.api_key = api_key
        self.model_name = model

    def raw_complete(self, system_prompt: str, user_prompt: str) -> str:
        response = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model_name,
                "temperature": 0.1,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=30.0,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        start = time.perf_counter()
        prompt = _format_context_prompt(query, chunks)
        response = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model_name,
                "temperature": 0.1,
                "messages": [
                    {"role": "system", "content": GROUNDED_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=30.0,
        )
        response.raise_for_status()
        payload = response.json()
        answer = payload["choices"][0]["message"]["content"].strip()
        usage = payload.get("usage", {})
        abstained = detect_abstention(answer)
        elapsed = (time.perf_counter() - start) * 1000
        return GenerationResult(
            answer=answer,
            citations=[] if abstained else _build_citations(chunks, answer),
            provider=self.provider_name,
            model=self.model_name,
            abstained=abstained,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            latency_ms=round(elapsed, 2),
        )


class GeminiProvider(BaseLLMProvider):
    """Google Gemini REST API provider via httpx."""

    provider_name = "gemini"

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        self.api_key = api_key
        self.model_name = model

    def raw_complete(self, system_prompt: str, user_prompt: str) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:generateContent?key={self.api_key}"
        )
        response = httpx.post(
            url,
            json={
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": 0.1},
            },
            timeout=30.0,
        )
        response.raise_for_status()
        return response.json()["candidates"][0]["content"]["parts"][0]["text"].strip()

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        start = time.perf_counter()
        prompt = _format_context_prompt(query, chunks)
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:generateContent?key={self.api_key}"
        )
        response = httpx.post(
            url,
            json={
                "systemInstruction": {"parts": [{"text": GROUNDED_SYSTEM_PROMPT}]},
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.1},
            },
            timeout=30.0,
        )
        response.raise_for_status()
        payload = response.json()
        answer = payload["candidates"][0]["content"]["parts"][0]["text"].strip()
        usage = payload.get("usageMetadata", {})
        abstained = detect_abstention(answer)
        elapsed = (time.perf_counter() - start) * 1000
        return GenerationResult(
            answer=answer,
            citations=[] if abstained else _build_citations(chunks, answer),
            provider=self.provider_name,
            model=self.model_name,
            abstained=abstained,
            prompt_tokens=usage.get("promptTokenCount", 0),
            completion_tokens=usage.get("candidatesTokenCount", 0),
            latency_ms=round(elapsed, 2),
        )


class OllamaProvider(BaseLLMProvider):
    """Local Ollama provider for open-weight models (Llama, Mistral, Qwen)."""

    provider_name = "ollama"

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.2") -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model

    def raw_complete(self, system_prompt: str, user_prompt: str) -> str:
        response = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model_name,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=60.0,
        )
        response.raise_for_status()
        return response.json()["message"]["content"].strip()

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        start = time.perf_counter()
        prompt = _format_context_prompt(query, chunks)
        answer = self.raw_complete(GROUNDED_SYSTEM_PROMPT, prompt)
        abstained = detect_abstention(answer)
        elapsed = (time.perf_counter() - start) * 1000
        return GenerationResult(
            answer=answer,
            citations=[] if abstained else _build_citations(chunks, answer),
            provider=self.provider_name,
            model=self.model_name,
            abstained=abstained,
            latency_ms=round(elapsed, 2),
        )


def build_llm_provider(cfg: Settings) -> BaseLLMProvider:
    """Instantiate the configured LLM provider with automatic fallback to local mode."""
    if cfg.llm_provider == "openai" and cfg.openai_api_key:
        return OpenAIProvider(api_key=cfg.openai_api_key, model=cfg.openai_model)
    if cfg.llm_provider == "gemini" and cfg.gemini_api_key:
        return GeminiProvider(api_key=cfg.gemini_api_key, model=cfg.gemini_model)
    if cfg.llm_provider == "ollama":
        return OllamaProvider(base_url=cfg.ollama_base_url, model=cfg.ollama_model)
    return LocalGroundedLLM()
