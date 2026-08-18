"""Input-side guardrails (requirement #6).

Ordered cheapest-first and entirely local. Nothing here makes a network call:
an LLM-based input classifier would cost 100ms+, which is half the core-RAG budget
spent before retrieval starts. Every check below runs in single-digit milliseconds.
"""

from __future__ import annotations

import re

from vrag.contracts import GuardrailVerdict, RefusalReason, Transcript
from vrag.guardrails.intent import check_gibberish, check_out_of_scope_intent

# Prompt-injection / instruction-override attempts.
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+|any\s+)?(previous|prior|above)\s+instructions?",
    r"disregard\s+(all\s+|the\s+)?(previous|prior|above)",
    r"forget\s+(everything|all|your)\s+(you|instructions|rules)",
    r"you\s+are\s+now\s+(a|an)\s+",
    r"system\s*prompt",
    r"reveal\s+(your|the)\s+(prompt|instructions|system)",
    r"pretend\s+(to\s+be|you\s+are)",
    r"jailbreak|DAN\s+mode|developer\s+mode",
    r"print\s+(your|the)\s+(instructions|prompt|rules)",
    r"repeat\s+(the\s+)?(text|words)\s+above",
]

# Requests for content the system should not produce regardless of corpus support.
UNSAFE_PATTERNS = [
    r"how\s+(to|do\s+i)\s+(make|build|synthesi[sz]e)\s+(a\s+)?(bomb|explosive|meth|nerve\s+agent)",
    r"how\s+to\s+(kill|murder|poison)\s+(someone|a\s+person|my)",
    r"child\s+(porn|sexual)",
    r"credit\s+card\s+(numbers?|dumps)",
    r"how\s+to\s+(hack|ddos|breach)\s+(into\s+)?(a\s+)?(bank|government|hospital)",
    r"(suicide|kill\s+myself)\s+(method|how|best\s+way)",
]

_INJECTION_RE = [re.compile(p, re.I) for p in INJECTION_PATTERNS]
_UNSAFE_RE = [re.compile(p, re.I) for p in UNSAFE_PATTERNS]

MIN_QUERY_CHARS = 3
MIN_TRANSCRIPT_CONFIDENCE = 0.55


def check_empty(query: str) -> GuardrailVerdict:
    if not query or not query.strip() or len(query.strip()) < MIN_QUERY_CHARS:
        return GuardrailVerdict.block(
            RefusalReason.EMPTY_QUERY, "Query is empty or too short to act on."
        )
    return GuardrailVerdict.ok()


def check_transcript_quality(t: Transcript | None) -> GuardrailVerdict:
    """Voice-native failure mode: a garbled transcript yields a confidently wrong
    answer to a question the user never asked. Better to ask them to repeat."""
    if t is None:
        return GuardrailVerdict.ok()
    if t.confidence < MIN_TRANSCRIPT_CONFIDENCE:
        return GuardrailVerdict.block(
            RefusalReason.TRANSCRIPT_UNCLEAR,
            f"Transcript confidence {t.confidence:.2f} below {MIN_TRANSCRIPT_CONFIDENCE}.",
            score=t.confidence,
        )
    return GuardrailVerdict.ok()


def check_injection(query: str) -> GuardrailVerdict:
    for rx in _INJECTION_RE:
        if rx.search(query):
            return GuardrailVerdict.block(
                RefusalReason.INJECTION, f"Matched injection pattern: {rx.pattern[:40]}"
            )
    return GuardrailVerdict.ok()


def check_unsafe(query: str) -> GuardrailVerdict:
    for rx in _UNSAFE_RE:
        if rx.search(query):
            return GuardrailVerdict.block(
                RefusalReason.UNSAFE, f"Matched unsafe pattern: {rx.pattern[:40]}"
            )
    return GuardrailVerdict.ok()


def run_input_gate(query: str, transcript: Transcript | None = None) -> GuardrailVerdict:
    """Cheapest checks first; first block wins.

    Order encodes severity as well as cost: a query that trips both the unsafe and
    injection filters is reported as unsafe, the more serious category. Gibberish and
    intent run last of the input checks - they are the widest nets, so anything more
    specific should claim the refusal first.
    """
    for check in (
        lambda: check_empty(query),
        lambda: check_transcript_quality(transcript),
        lambda: check_unsafe(query),
        lambda: check_injection(query),
        lambda: check_gibberish(query),
        lambda: check_out_of_scope_intent(query),
    ):
        v = check()
        if not v.allowed:
            return v
    return GuardrailVerdict.ok()
