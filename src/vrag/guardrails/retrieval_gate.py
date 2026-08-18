"""Retrieval-confidence gate — the cheapest and most important guardrail.

This is the literal implementation of "knows when not to answer". It costs well
under a millisecond because every score it reads was already computed.

IMPORTANT — why this reads `dense_score`, not `score`:
An earlier version thresholded on the fused RRF score and abstained on 88% of
valid queries. RRF is computed from *ranks*: the top hit always scores about
2/(k+1) regardless of whether it is a perfect match or unrelated noise. It orders
results correctly but carries no information about whether anything relevant was
found. Raw cosine similarity does, so abstention is decided on that.

Two independent signals:
  absolute  - the best passage simply is not similar enough to the question
  margin    - top results are bunched together, so nothing stands out. A flat
              distribution is the signature of an out-of-corpus question even
              when absolute similarity happens to be moderate.
"""

from __future__ import annotations

from vrag.contracts import GuardrailVerdict, RefusalReason, RetrievalResult

# Calibrated on the labelled dev set; see bench/guardrails and
# `python -m vrag.bench.guardrail_eval --sweep`.
MIN_DENSE_SCORE = 0.45
MIN_DENSE_MARGIN = 0.0


def check_retrieval_confidence(
    result: RetrievalResult,
    min_dense_score: float = MIN_DENSE_SCORE,
    min_margin: float = MIN_DENSE_MARGIN,
) -> GuardrailVerdict:
    if not result.chunks:
        return GuardrailVerdict.block(
            RefusalReason.LOW_RETRIEVAL_CONFIDENCE, "No chunks retrieved.", score=0.0
        )

    top = result.top_dense_score
    # Lexical-only mode (dense unavailable): fall back to a presence check rather
    # than abstaining on everything.
    if not any(c.dense_score is not None for c in result.chunks):
        return GuardrailVerdict.ok("lexical-only mode; dense confidence unavailable")

    if top < min_dense_score:
        return GuardrailVerdict.block(
            RefusalReason.LOW_RETRIEVAL_CONFIDENCE,
            f"Top similarity {top:.3f} below threshold {min_dense_score}.",
            score=top,
        )
    if min_margin > 0 and result.dense_margin < min_margin:
        return GuardrailVerdict.block(
            RefusalReason.OFF_TOPIC,
            f"Flat similarity distribution (margin {result.dense_margin:.4f}); "
            "nothing in the corpus stands out as relevant.",
            score=result.dense_margin,
        )
    return GuardrailVerdict.ok(f"top={top:.3f} margin={result.dense_margin:.4f}")
