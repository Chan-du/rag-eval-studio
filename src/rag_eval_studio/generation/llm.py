"""Grounded RAG generation with inline citations and pluggable LLM providers."""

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
    "brackets like [1] or [2]. If the context does not contain enough information, "
    "explicitly say so rather than guessing."
)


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


class LocalGroundedLLM(BaseLLMProvider):
    """Deterministic, zero-API-key extractive synthesizer with strict inline citations.

    Selects the highest-signal sentences from retrieved context chunks based on
    query-term overlap and retrieval rank, guaranteeing 100% groundedness for
    offline demos, CI tests, and reproducible benchmarking.
    """

    provider_name = "local"
    model_name = "extractive-grounded-v1"

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        start = time.perf_counter()
        if not chunks:
            elapsed = (time.perf_counter() - start) * 1000
            return GenerationResult(
                answer="I could not find relevant context in the knowledge base to answer this question.",
                citations=[],
                provider=self.provider_name,
                model=self.model_name,
                latency_ms=round(elapsed, 2),
            )

        query_terms = set(tokenize(query))
        scored_sentences: list[tuple[float, int, str]] = []

        for idx, rc in enumerate(chunks, start=1):
            sentences = _SENTENCE_RE.split(rc.chunk.text.strip())
            for sentence in sentences:
                clean = sentence.strip()
                if len(clean) < 25:
                    continue
                sent_terms = set(tokenize(clean))
                overlap = len(query_terms & sent_terms) / max(len(query_terms), 1)
                rank_bonus = 1.0 / (idx + 1.0)
                score = (0.75 * overlap) + (0.25 * rank_bonus)
                scored_sentences.append((score, idx, clean))

        scored_sentences.sort(key=lambda item: item[0], reverse=True)

        selected: list[str] = []
        seen_normalized: set[str] = set()
        for _score, idx, sentence in scored_sentences:
            norm = sentence.lower()[:80]
            if norm in seen_normalized:
                continue
            seen_normalized.add(norm)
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
        elapsed = (time.perf_counter() - start) * 1000
        return GenerationResult(
            answer=answer,
            citations=_build_citations(chunks, answer),
            provider=self.provider_name,
            model=self.model_name,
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
        elapsed = (time.perf_counter() - start) * 1000
        return GenerationResult(
            answer=answer,
            citations=_build_citations(chunks, answer),
            provider=self.provider_name,
            model=self.model_name,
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

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        start = time.perf_counter()
        prompt = _format_context_prompt(query, chunks)
        response = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model_name,
                "stream": False,
                "messages": [
                    {"role": "system", "content": GROUNDED_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=60.0,
        )
        response.raise_for_status()
        payload = response.json()
        answer = payload["message"]["content"].strip()
        elapsed = (time.perf_counter() - start) * 1000
        return GenerationResult(
            answer=answer,
            citations=_build_citations(chunks, answer),
            provider=self.provider_name,
            model=self.model_name,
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
