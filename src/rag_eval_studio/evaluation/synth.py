"""Synthetic golden evaluation dataset generator for bootstrapping evals on any corpus."""

from __future__ import annotations

import json
import re
from pathlib import Path

from rag_eval_studio.generation.llm import BaseLLMProvider
from rag_eval_studio.models import Chunk, EvalSample

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)

_SYNTH_SYSTEM_PROMPT = (
    "You are an AI benchmark author. Given a document section, generate 1 concise, realistic "
    "technical question answerable ONLY from the text, plus a concise reference answer. "
    'Return ONLY a JSON array of objects: [{"question": "...", "reference_answer": "..."}].'
)


class SyntheticEvalGenerator:
    """Bootstraps a golden Q&A EvalSample dataset from any set of indexed chunks."""

    def __init__(self, llm: BaseLLMProvider | None = None) -> None:
        self.llm = llm

    def generate(
        self,
        chunks: list[Chunk],
        max_samples: int = 12,
        use_llm: bool = False,
        include_unanswerable: bool = True,
    ) -> list[EvalSample]:
        """Create EvalSamples covering distinct sections across the indexed corpus."""
        if not chunks or max_samples <= 0:
            return []

        # Pick diverse chunks across documents & sections
        seen_sections: set[tuple[str, str]] = set()
        selected_chunks: list[Chunk] = []
        for chunk in chunks:
            key = (chunk.doc_id, chunk.section)
            if key in seen_sections or len(chunk.text.strip()) < 60:
                continue
            seen_sections.add(key)
            selected_chunks.append(chunk)
            if len(selected_chunks) >= max_samples:
                break

        samples: list[EvalSample] = []
        target_answerable = max_samples - 1 if (include_unanswerable and max_samples >= 4) else max_samples

        for idx, chunk in enumerate(selected_chunks[:target_answerable], start=1):
            sample = (
                self._generate_with_llm(idx, chunk)
                if (use_llm and self.llm is not None and self.llm.provider_name != "local")
                else self._generate_deterministic(idx, chunk)
            )
            if sample is not None:
                samples.append(sample)

        if include_unanswerable and max_samples >= 4:
            samples.append(
                EvalSample(
                    sample_id=f"synth_{len(samples) + 1:02d}",
                    category="unanswerable",
                    question="What was the exact 1998 maritime shipping tariff for Antarctic krill exports?",
                    relevant_doc_ids=[],
                    reference_answer="Insufficient context in the knowledge base to answer this question.",
                    unanswerable=True,
                )
            )

        return samples

    def _generate_deterministic(self, idx: int, chunk: Chunk) -> EvalSample | None:
        sentences = [s.strip() for s in _SENTENCE_RE.split(chunk.text.strip()) if len(s.strip()) >= 35]
        if not sentences:
            return None

        # Choose the most informative opening sentences as the reference answer
        reference = " ".join(sentences[:2])
        topic = chunk.section if chunk.section and chunk.section != chunk.title else chunk.title
        topic_clean = topic.strip().rstrip(":?.")

        lower_topic = topic_clean.lower()
        if lower_topic.startswith(("why ", "how ", "when ", "what ")):
            question = f"{topic_clean}?"
        elif "vs" in lower_topic or "versus" in lower_topic:
            question = f"What are the key differences and trade-offs in {topic_clean}?"
        else:
            question = f"How does {topic_clean} work according to {chunk.title}?"

        category = str(chunk.metadata.get("category") or chunk.doc_id)
        return EvalSample(
            sample_id=f"synth_{idx:02d}",
            category=category,
            question=question,
            relevant_doc_ids=[chunk.doc_id],
            reference_answer=reference,
            unanswerable=False,
        )

    def _generate_with_llm(self, idx: int, chunk: Chunk) -> EvalSample | None:
        assert self.llm is not None
        try:
            raw = self.llm.raw_complete(
                _SYNTH_SYSTEM_PROMPT,
                f"Document: {chunk.title}\nSection: {chunk.section}\nText:\n{chunk.text}",
            )
            match = _JSON_ARRAY_RE.search(raw)
            if not match:
                return self._generate_deterministic(idx, chunk)
            items = json.loads(match.group(0))
            if not items or not isinstance(items[0], dict):
                return self._generate_deterministic(idx, chunk)
            return EvalSample(
                sample_id=f"synth_{idx:02d}",
                category=str(chunk.metadata.get("category") or chunk.doc_id),
                question=str(items[0]["question"]).strip(),
                relevant_doc_ids=[chunk.doc_id],
                reference_answer=str(items[0]["reference_answer"]).strip(),
                unanswerable=False,
            )
        except Exception:
            return self._generate_deterministic(idx, chunk)

    @staticmethod
    def save_dataset(samples: list[EvalSample], path: Path) -> Path:
        """Write generated EvalSamples to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps([s.model_dump() for s in samples], indent=2),
            encoding="utf-8",
        )
        return path
