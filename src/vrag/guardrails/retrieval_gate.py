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

import re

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

# Script-aware thresholds (B3).
#
# Cross-lingual retrieval scores systematically lower than same-language retrieval:
# a Hindi question matching an English passage has to bridge a language gap that an
# English question does not. Measured over 120 labelled in-corpus queries on the
# shipped index:
#
#            min    p05    p10    p25   median
#   English  0.418  0.546  0.601  0.679  0.769
#   Hindi    0.406  0.499  0.541  0.598  0.708      <- median 0.061 lower
#
# A single threshold therefore penalizes Hindi speakers for the language they asked
# in. At 0.55 the false-abstention rates were:
#
#            English  6.7%      Hindi 13.3%       <- exactly 2x
#
# 0.51 for Devanagari equalizes them (~6% each). This is a fairness fix as much as a
# quality one: on an Indic dataset, Hindi questions getting refused twice as often as
# identical English questions is the single most visible failure this system could have.
# Expressed as an OFFSET from the base threshold, not as an independent value.
# A separate per-script dict would silently ignore any tuning applied to
# MIN_DENSE_SCORE - including the calibration sweep in bench/guardrail_eval, which
# is exactly how an earlier bug made the sweep measure the same config 11 times.
# With an offset, sweeping the base moves both languages together and preserves the
# measured gap.
#
# -0.04 is empirically derived: it equalizes the false-abstention rate (English 6.7%
# at 0.55, Hindi 5.8% at 0.50), rather than the median gap of 0.061.
CROSS_LINGUAL_OFFSET = -0.04

# Devanagari through Malayalam - every script in MSMARCO-XI, so adding Marathi,
# Tamil or Bengali later inherits this treatment automatically.
_INDIC_RE = re.compile(r"[\u0900-\u0D7F]")

# B6: the block above is *one* range covering nine scripts, which was fine while
# Hindi was the only Indic language but reported Tamil as "deva" in refusal
# messages - a wrong label in the one string a user actually reads. The per-script
# ranges below name the script correctly; the offset table decides what to do with
# the name. Ordered as in Unicode, one contiguous range each.
_SCRIPT_RANGES: tuple[tuple[str, str], ...] = (
    ("deva", r"\u0900-\u097F"),  # Hindi, Marathi
    ("beng", r"\u0980-\u09FF"),
    ("guru", r"\u0A00-\u0A7F"),
    ("gujr", r"\u0A80-\u0AFF"),
    ("orya", r"\u0B00-\u0B7F"),
    ("taml", r"\u0B80-\u0BFF"),  # Tamil
    ("telu", r"\u0C00-\u0C7F"),
    ("knda", r"\u0C80-\u0CFF"),
    ("mlym", r"\u0D00-\u0D7F"),
)
_SCRIPT_RES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(f"[{rng}]")) for name, rng in _SCRIPT_RANGES
)

# Per-script threshold offsets, still expressed relative to MIN_DENSE_SCORE so the
# calibration sweep moves every language together (see the note above).
#
# Every non-Latin script defaults to CROSS_LINGUAL_OFFSET rather than to 0.0. The
# failure mode being avoided is a newly-added language silently inheriting the
# *English* threshold and over-refusing - the exact bug B3 fixed for Hindi, which
# would otherwise have to be rediscovered once per language.
#
# See bench_results/MULTILINGUAL.md for the per-script false-abstention measurements
# that justify (or qualify) this default for Tamil specifically.
SCRIPT_OFFSETS: dict[str, float] = {"latin": 0.0}


# ---------------------------------------------------------------------------
# Anchor-language scoring (the Tamil fix)
# ---------------------------------------------------------------------------
#
# MULTILINGUAL.md §4 established that `top_dense_score` carries no abstention
# signal in Tamil (AUC 0.489, below chance) and diagnosed the mechanism: a Tamil
# query matches an *aligned Tamil* passage, so it is a same-language comparison
# that scores high on surface similarity regardless of relevance. §4 concluded
# the fix could not come from calibration, because no threshold separates two
# populations that coincide.
#
# The hypothesis: score a different comparison. The corpus is English-anchored;
# the Indic renderings exist so retrieval can FIND things. Judging confidence in
# the anchor language should restore the cross-lingual gap that leaves room for
# relevance to show up.
#
# MEASURED, and it is not enough. 4,000 docs / 200 labelled queries, AUC:
#
#             top_dense_score   anchor (English) score
#   English        0.613                 0.616     (no change)
#   Hindi          0.680                 0.680     (no change)
#   Tamil          0.489                 0.553     (+0.064, still ~chance)
#
# +0.064 in Tamil is a real, reproducible improvement and it is nowhere near
# sufficient. On this module's own verdict scale 0.553 is still "none - threshold
# is arbitrary", and the threshold sweep shows why: at every cut point Tamil's
# false-abstention rate and its miss-catch rate move together (43.3% vs 42.9% at
# 0.45), which is the signature of refusing at random. The best variant tried,
# per-query-normalised anchor score (`z_en`), reaches only 0.595.
#
# An earlier run at 1,500 docs / 78 queries put Tamil anchor AUC at 0.669 and did
# NOT replicate at full scale. That gap between a promising small sample and the
# real number is worth more than the fix would have been - it is exactly the kind
# of result that ships as a feature when nobody re-measures it.
#
# So MULTILINGUAL.md §4's conclusion stands unchanged: repairing Tamil abstention
# needs a different CLASS of signal - an answerability cross-encoder over top-1,
# or an encoder with genuine Tamil strength - not another statistic derived from
# the same embedding space. Full write-up: MULTILINGUAL.md §4b.
#
# The machinery below is kept because it is cheap, correct, measured, and is the
# scaffolding any future answerability signal plugs into. It is OFF, because a
# 0.553 signal does not justify refusing real users' questions.
ANCHOR_BASE = 0.55
ANCHOR_OFFSETS: dict[str, float] = {"latin": 0.0, "deva": -0.10, "taml": -0.15}
ANCHOR_DEFAULT_OFFSET = -0.15

# OFF, on measurement rather than caution. Do not flip this without re-running
# `python -m vrag.bench.gate_eval` and reading the auc_anchor column.
USE_ANCHOR_SCORE = False


# Scripts whose abstention signal is discriminative enough to be acted on.
#
# Measured AUC of the shipped gate signal (MULTILINGUAL.md §4): English 0.613,
# Hindi 0.680, Tamil 0.489 - below chance. Anything at chance means the gate
# cannot tell a good retrieval from a bad one, and callers that route on
# "retrieval looks confident" are, for that script, routing on noise.
#
# Consumed by the extractive fast path, which skips the LLM when retrieval looks
# confident. For Tamil that is actively harmful: 70% of Tamil queries retrieve
# nothing relevant, Tamil cosines are the HIGHEST of any language (inflated by
# same-language matching), so the fast path fires on 73% of Tamil queries and
# 70% of those are misses. Skipping the model there discards the only component
# left that can read the passage and say it does not answer the question.
_NON_DISCRIMINATIVE_SCRIPTS = frozenset({"taml"})


def gate_signal_is_usable(text: str) -> bool:
    """False where `top_dense_score` is known not to separate hits from misses."""
    return detect_script(text) not in _NON_DISCRIMINATIVE_SCRIPTS


def anchor_threshold_for(text: str, base: float | None = None) -> float:
    base = ANCHOR_BASE if base is None else base
    script = detect_script(text)
    return base + ANCHOR_OFFSETS.get(script, ANCHOR_DEFAULT_OFFSET)


def detect_script(text: str) -> str:
    """Name the script of a query: 'deva', 'taml', ... or 'latin'.

    Presence rather than majority: a code-mixed query with any Indic content still
    has to bridge the cross-lingual gap, so it should get the cross-lingual
    threshold. First matching range wins, which for a genuinely mixed-script query
    is arbitrary but harmless - every Indic script carries the same offset.
    """
    text = text or ""
    for name, pattern in _SCRIPT_RES:
        if pattern.search(text):
            return name
    return "latin"


def offset_for_script(script: str) -> float:
    """Any non-Latin script is cross-lingual against an English-anchored corpus."""
    if script in SCRIPT_OFFSETS:
        return SCRIPT_OFFSETS[script]
    return CROSS_LINGUAL_OFFSET if script != "latin" else 0.0


def threshold_for(text: str, base: float | None = None) -> float:
    base = MIN_DENSE_SCORE if base is None else base
    return base + offset_for_script(detect_script(text))


def check_retrieval_confidence(
    result: RetrievalResult,
    min_dense_score: float | None = None,
    min_margin: float | None = None,
    use_anchor: bool | None = None,
) -> GuardrailVerdict:
    """Thresholds resolve at CALL time, not definition time.

    Binding them as default arguments (`min_dense_score=MIN_DENSE_SCORE`) captures
    the value once when the module is imported, so the calibration sweep's
    reassignment of the module global silently had no effect and every threshold
    produced identical scores. Reading the global here makes tuning actually work.
    """
    # Captured BEFORE defaulting: the anchor branch below must be able to tell a
    # caller-supplied threshold from the resolved default, and after this block
    # `min_dense_score` is never None again.
    caller_pinned_threshold = min_dense_score is not None
    if min_dense_score is None:
        # Script-aware by default so Hindi queries are not held to a stricter
        # standard than English ones. An explicit argument always wins.
        min_dense_score = threshold_for(result.query)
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

    # Anchor-language scoring, when enabled AND available. Falls through to the
    # native score if no anchor index was built, so a single-language corpus or an
    # older retriever behaves exactly as before rather than failing closed.
    if use_anchor is None:
        use_anchor = USE_ANCHOR_SCORE
    if use_anchor and result.anchor_dense_score is not None and not caller_pinned_threshold:
        anchor = result.anchor_dense_score
        anchor_min = anchor_threshold_for(result.query)
        if anchor < anchor_min:
            return GuardrailVerdict.block(
                RefusalReason.LOW_RETRIEVAL_CONFIDENCE,
                f"Anchor-language similarity {anchor:.3f} below threshold "
                f"{anchor_min:.2f} ({detect_script(result.query)} script).",
                score=anchor,
            )
        return GuardrailVerdict.ok(f"anchor={anchor:.3f} top={top:.3f}")

    if top < min_dense_score:
        return GuardrailVerdict.block(
            RefusalReason.LOW_RETRIEVAL_CONFIDENCE,
            f"Top similarity {top:.3f} below threshold {min_dense_score} "
            f"({detect_script(result.query)} script).",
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
