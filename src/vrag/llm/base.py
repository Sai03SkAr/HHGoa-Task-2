"""Generation provider interface + the no-LLM extractive fast path."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from vrag.contracts import RetrievedChunk


@dataclass
class Generation:
    text: str
    provider: str
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    tokens: int = 0


class LLMProvider(Protocol):
    name: str

    def generate(self, query: str, chunks: list[RetrievedChunk], max_tokens: int = 160) -> Generation: ...


SYSTEM_PROMPT = """You answer strictly from the provided context passages.

Rules:
- Use ONLY facts stated in the context. Never add outside knowledge.
- If the context does not contain the answer, reply exactly: INSUFFICIENT_CONTEXT
- Cite the passage you used as [id] at the end of the sentence it supports.
- Answer in the same language as the question.
- Be concise: one to three sentences."""


def build_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    ctx = "\n\n".join(f"[{c.chunk.chunk_id}] {c.chunk.context_text}" for c in chunks)
    return f"Context passages:\n{ctx}\n\nQuestion: {query}\n\nAnswer:"


_SENT = re.compile(r"(?<=[.!?।॥])\s+")

# Interrogatives carry no retrieval signal and match almost any sentence.
QUESTION_WORDS = {
    "what", "when", "where", "who", "whom", "whose", "which", "why", "how",
    "does", "did", "the", "and", "for", "are", "was", "were", "is", "a", "an",
}


class ExtractiveGenerator:
    """Last-resort / fast-path generator that uses no LLM at all.

    Picks the context sentence with the highest query-term overlap. Grounded by
    construction (the text is copied verbatim from a retrieved passage), costs
    well under a millisecond, and keeps the system answering when every LLM
    provider is unreachable.
    """

    name = "extractive"

    def generate(self, query: str, chunks: list[RetrievedChunk], max_tokens: int = 160) -> Generation:
        import time

        t0 = time.perf_counter()
        if not chunks:
            return Generation(text="INSUFFICIENT_CONTEXT", provider=self.name)

        q_terms = {
            w.lower()
            for w in re.findall(r"\w+", query)
            if len(w) > 2 and w.lower() not in QUESTION_WORDS
        }
        best, best_score, best_id = "", -1.0, ""
        for c in chunks:
            for sent in _SENT.split(c.chunk.context_text):
                s = sent.strip()
                if len(s) < 20:
                    continue
                terms = {w.lower() for w in re.findall(r"\w+", s)}
                if not terms:
                    continue
                overlap = len(q_terms & terms) / (len(q_terms) or 1)
                # Tie-break toward the more informative sentence. Query-term
                # overlap alone cannot separate "X Corporation is well known"
                # from the actual definition of X - both contain the term once.
                # A small capped length bonus picks the substantive one without
                # letting a rambling sentence outrank a genuinely better match.
                score = overlap + 0.0008 * min(len(s.split()), 45)
                if score > best_score:
                    best, best_score, best_id = s, score, c.chunk.chunk_id

        dt = (time.perf_counter() - t0) * 1000
        if not best or best_score <= 0:
            return Generation(text="INSUFFICIENT_CONTEXT", provider=self.name, ttft_ms=dt, total_ms=dt)
        return Generation(text=f"{best} [{best_id}]", provider=self.name, ttft_ms=dt, total_ms=dt)
