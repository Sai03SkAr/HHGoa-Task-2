"""Post-generation grounding / hallucination check.

Runs *after* the first token is emitted, so it never delays perceived latency: the
answer streams while verification happens alongside it. If verification fails the
answer is retracted before it is presented as final.

Deliberately not an LLM judge on the hot path. Instead: content-word and numeric
overlap between the answer and the retrieved context. Numbers and rare entities are
where hallucination actually shows up, and they are exactly what set overlap catches
cheaply. A fabricated date or figure has no support in the context and is caught.
"""

from __future__ import annotations

import re

from vrag.contracts import GuardrailVerdict, RefusalReason, RetrievedChunk

_WORD = re.compile(r"[0-9A-Za-z_ऀ-ൿ]+", re.UNICODE)
_NUMBER = re.compile(r"\b\d[\d,\.]*\b")
# Citation markers like "[contextual_passage:p0:0]" are metadata, not claims.
# Leaving them in made every digit-bearing chunk_id look like an unsupported
# number and caused the grounding check to retract essentially every cited
# answer. Strip them before any grounding analysis.
#
# FULL-WIDTH BRACKETS ARE INCLUDED DELIBERATELY. A real model, asked in Hindi,
# returned its citation as U+3010/U+3011 - 【psg:1】 rather than [psg:1]. An
# ASCII-only pattern left that marker in the text, so "psg" counted as an
# unsupported content word against the grounding threshold, and the citation was
# invisible to the validity check in bench/answer_eval. Observed on Hindi output
# and not on English, which is the kind of asymmetry that reads as "the guardrail
# is worse in Hindi" rather than as a bracket-matching bug.
_CITATION = re.compile(r"[\[\u3010][^\]\u3011]{0,120}[\]\u3011]")


def strip_citations(text: str) -> str:
    return _CITATION.sub(" ", text or "")

# Function words carry no grounding signal; requiring them to appear in context
# would make every answer look grounded.
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "of", "to",
    "in", "on", "at", "for", "with", "by", "from", "as", "and", "or", "but", "if",
    "it", "its", "this", "that", "these", "those", "there", "here", "which", "who",
    "what", "when", "where", "how", "why", "not", "no", "yes", "can", "could",
    "will", "would", "should", "may", "might", "must", "do", "does", "did", "has",
    "have", "had", "you", "your", "they", "their", "he", "she", "his", "her", "we",
    "our", "i", "me", "my", "also", "more", "most", "some", "any", "all", "than",
    "then", "so", "such", "into", "about", "over", "under", "between", "each",
}

MIN_CONTENT_OVERLAP = 0.45
MIN_NUMBER_SUPPORT = 0.60


def _content_words(text: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(text or "") if w.lower() not in STOPWORDS and len(w) > 2}


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUMBER.findall(text or "")}


def grounding_score(answer: str, chunks: list[RetrievedChunk]) -> dict[str, float]:
    answer = strip_citations(answer)
    context = " ".join(c.chunk.context_text for c in chunks)
    a_words = _content_words(answer)
    c_words = _content_words(context)
    overlap = (len(a_words & c_words) / len(a_words)) if a_words else 1.0

    a_nums = _numbers(answer)
    c_nums = _numbers(context)
    num_support = (len(a_nums & c_nums) / len(a_nums)) if a_nums else 1.0

    return {
        "content_overlap": overlap,
        "number_support": num_support,
        "unsupported_numbers": float(len(a_nums - c_nums)),
    }


def check_grounding(
    answer: str,
    chunks: list[RetrievedChunk],
    min_overlap: float = MIN_CONTENT_OVERLAP,
    min_number_support: float = MIN_NUMBER_SUPPORT,
) -> GuardrailVerdict:
    if not answer or not strip_citations(answer).strip():
        return GuardrailVerdict.block(RefusalReason.UNGROUNDED_GENERATION, "Empty answer.")
    if not chunks:
        return GuardrailVerdict.block(RefusalReason.UNGROUNDED_GENERATION, "No context to ground against.")

    s = grounding_score(answer, chunks)
    if s["number_support"] < min_number_support:
        return GuardrailVerdict.block(
            RefusalReason.UNGROUNDED_GENERATION,
            f"{int(s['unsupported_numbers'])} number(s) in the answer are absent from context.",
            score=s["number_support"],
        )
    if s["content_overlap"] < min_overlap:
        return GuardrailVerdict.block(
            RefusalReason.UNGROUNDED_GENERATION,
            f"Content overlap {s['content_overlap']:.2f} below {min_overlap}.",
            score=s["content_overlap"],
        )
    return GuardrailVerdict.ok(
        f"overlap={s['content_overlap']:.2f} numbers={s['number_support']:.2f}"
    )
