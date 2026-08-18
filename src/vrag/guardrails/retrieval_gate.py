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

# Calibrated against the labelled dev set + red-team cases:
#   `python -m vrag.bench.guardrail_eval --sweep`
#
#   thr    abstention-recall   precision      F1     false-abstain
#   0.45         0.656           0.955       0.778       1.6%
#   0.55         0.844           0.844       0.844       7.9%   <- shipped
#   0.60         0.969           0.795       0.873      12.7%   (best F1)
#   0.70         0.969           0.585       0.729      34.9%
#
# 0.60 maximizes F1, but refuses roughly 1 in 8 legitimate questions. 0.55 gives up
# 3.3% F1 to cut false refusals by 38%, which is the better product trade: wrongly
# refusing a good question is more visible and more damaging than occasionally
# answering a marginal one, and unsafe/injection inputs are caught by the input gate
# regardless of this value.
MIN_DENSE_SCORE = 0.55
MIN_DENSE_MARGIN = 0.0


def check_retrieval_confidence(
    result: RetrievalResult,
    min_dense_score: float | None = None,
    min_margin: float | None = None,
) -> GuardrailVerdict:
    """Thresholds resolve at CALL time, not definition time.

    Binding them as default arguments (`min_dense_score=MIN_DENSE_SCORE`) captures
    the value once when the module is imported, so the calibration sweep's
    reassignment of the module global silently had no effect and every threshold
    produced identical scores. Reading the global here makes tuning actually work.
    """
    if min_dense_score is None:
        min_dense_score = MIN_DENSE_SCORE
    if min_margin is None:
        min_margin = MIN_DENSE_MARGIN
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
