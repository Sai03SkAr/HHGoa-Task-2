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
- Cite the passage you used as [1], [2] etc. at the end of the sentence it
  supports. Use only the numbers shown in the context. Never write a number in
  prose, and never invent one.
- Be concise: one to three sentences."""


# Script -> the language the answer must be written in. The corpus is en/hi/ta
# (bench_results/MULTILINGUAL.md); a romanized code-mixed query reads as 'latin'
# and gets English, which is what a Hinglish asker expects back.
_ANSWER_LANGUAGE = {"latin": "English", "deva": "Hindi", "taml": "Tamil"}


def answer_language(query: str) -> str:
    from vrag.guardrails.retrieval_gate import detect_script

    return _ANSWER_LANGUAGE.get(detect_script(query), "English")


def build_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    """Render the context with ORDINAL citation labels, not raw chunk ids.

    The ids are structured and long ("contextual_passage:p4:0"), and a real model
    will not copy one back. Measured against gpt-oss-20b on 6 answerable queries
    across all three languages: every single citation came back truncated to the
    doc_id fragment - `[contextual_passage:p0:0]` was cited as `[p0]` - which is
    0/6 valid citations, in English, Hindi and Tamil alike. Instructing the model
    harder did not move it: an explicit "copy the id EXACTLY and IN FULL,
    including every colon and digit, never shorten it to [p4]" produced
    byte-identical output. That is the real cause of the citation-validity drop
    from 0.98 (extractive) to 0.70-0.93 (real LLM) in bench_results/answers.

    So the fix is on our side of the wire: hand the model a label short enough
    that copying it is trivial, and map it back to the real chunk_id on the way
    out (`restore_citations`). Everything downstream - the grounding check, the
    citation-validity metric, the UI - keeps seeing real chunk ids.

    The language directive is explicit for the same reason. "Answer in the same
    language as the question" is an inference the model has to make and sometimes
    gets wrong: the English query "can h pylori cause vomiting" was answered in
    fluent GERMAN. Naming the language outright removes the inference.
    """
    ctx = "\n\n".join(f"[{i}] {c.chunk.context_text}" for i, c in enumerate(chunks, 1))
    return (
        f"Context passages:\n{ctx}\n\nQuestion: {query}\n\n"
        f"Write the answer in {answer_language(query)}.\n\nAnswer:"
    )


# A citation the model emitted: an ordinal in ASCII or full-width brackets. The
# full-width pair is not hypothetical - a live model returned 【1】 on Hindi
# prompts (see guardrails/grounding.py), and an ASCII-only pattern would leave
# that unmapped and score a correct citation as invalid.
_ORDINAL_CITE = re.compile(r"[\[\u3010]\s*(\d{1,2})\s*[\]\u3011]")


def restore_citations(text: str, chunks: list[RetrievedChunk]) -> str:
    """Map the model's ordinal citations back to real chunk ids.

    An ordinal outside 1..len(chunks) is left exactly as written rather than
    dropped or clamped: it is a citation pointing at nothing, and the
    citation-validity metric exists to count those. Silently repairing them
    would report a clean number for a model that cited a passage it was
    never given.
    """
    if not text or not chunks:
        return text

    def sub(m: re.Match) -> str:
        i = int(m.group(1))
        if 1 <= i <= len(chunks):
            return f"[{chunks[i - 1].chunk.chunk_id}]"
        return m.group(0)

    return _ORDINAL_CITE.sub(sub, text)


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
