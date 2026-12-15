"""Optional LLM-as-a-Judge evaluator for Faithfulness, Context Relevance, and Correctness."""

from __future__ import annotations

import json
import re

from rag_eval_studio.generation.llm import BaseLLMProvider
from rag_eval_studio.models import LLMJudgeScore, RetrievedChunk

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)

_JUDGE_SYSTEM_PROMPT = (
    "You are a strict RAG evaluation judge. Given a question, retrieved context snippets, "
    "a reference answer, and a generated answer, return ONLY a JSON object with keys:\n"
    '  "faithfulness": integer 1-5 (are all claims strictly supported by the retrieved context?),\n'
    '  "context_relevance": integer 1-5 (do the retrieved snippets contain what is needed?),\n'
    '  "answer_correctness": integer 1-5 (does the answer match the reference answer accurately?),\n'
    '  "reasoning": concise one-sentence justification.'
)


class LLMJudge:
    """Grades RAG responses using any configured LLM provider implementing raw_complete."""

    def __init__(self, llm: BaseLLMProvider) -> None:
        self.llm = llm

    def score(
        self,
        question: str,
        answer: str,
        reference_answer: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> LLMJudgeScore | None:
        """Return normalized 0-1 LLM-as-a-Judge scores, or None if provider is local."""
        if self.llm.provider_name == "local":
            return None

        context_text = "\n\n".join(
            f"[{i}] ({rc.chunk.title} — {rc.chunk.section}): {rc.chunk.text}"
            for i, rc in enumerate(retrieved_chunks, start=1)
        )
        user_prompt = (
            f"Question: {question}\n\n"
            f"Retrieved Context:\n{context_text}\n\n"
            f"Reference Answer: {reference_answer}\n\n"
            f"Generated Answer: {answer}\n\n"
            "Return JSON only:"
        )
        raw = self.llm.raw_complete(_JUDGE_SYSTEM_PROMPT, user_prompt)
        match = _JSON_BLOCK_RE.search(raw)
        if not match:
            return None
        parsed = json.loads(match.group(0))

        def _norm(val: object) -> float:
            num = float(val) if isinstance(val, (int, float, str)) else 1.0
            clamped = max(1.0, min(5.0, num))
            return round((clamped - 1.0) / 4.0, 4)

        return LLMJudgeScore(
            faithfulness=_norm(parsed.get("faithfulness", 1)),
            context_relevance=_norm(parsed.get("context_relevance", 1)),
            answer_correctness=_norm(parsed.get("answer_correctness", 1)),
            reasoning=str(parsed.get("reasoning", "")).strip(),
        )
