"""Typed contracts between every pipeline stage.

These are frozen interfaces. Nothing in the pipeline passes a loose dict across a
stage boundary; every hand-off is one of these models. This is what makes the
harness (requirement #5) inspectable and the trace records reliable.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------
# Stage 1: speech -> text
# --------------------------------------------------------------------------


class Transcript(BaseModel):
    """Output of the STT stage."""

    text: str
    lang: str = "en-IN"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    is_final: bool = True
    provider: str = "unknown"
    # Latency accounting: when audio ended vs when the final transcript landed.
    audio_end_ms: float | None = None
    final_ms: float | None = None

    @property
    def stt_latency_ms(self) -> float | None:
        if self.audio_end_ms is None or self.final_ms is None:
            return None
        return self.final_ms - self.audio_end_ms


# --------------------------------------------------------------------------
# Stage 2: retrieval
# --------------------------------------------------------------------------


class Chunk(BaseModel):
    """A unit produced by a chunking strategy and stored in the index."""

    chunk_id: str
    text: str
    # parent_text powers small-to-big retrieval: we match on `text` but hand the
    # model the wider `parent_text` window.
    parent_text: str | None = None
    doc_id: str = ""
    strategy: str = ""
    lang: str = "en"
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def context_text(self) -> str:
        return self.parent_text or self.text


class RetrievedChunk(BaseModel):
    """A chunk plus its retrieval scores.

    `score` is the fused RRF score and orders results. It is NOT a relevance
    measure: RRF is computed from ranks alone, so the top hit scores ~2/(k+1)
    whether it is a perfect match or unrelated. Confidence decisions must use
    `dense_score` (true cosine similarity), which is what the retrieval gate reads.
    """

    chunk: Chunk
    score: float
    dense_score: float | None = None
    lexical_score: float | None = None
    dense_rank: int | None = None
    lexical_rank: int | None = None
    source: str = "hybrid"


class RetrievalResult(BaseModel):
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    query: str
    strategy: str = ""
    timings_ms: dict[str, float] = Field(default_factory=dict)
    # Best cosine against the corpus's ANCHOR language (English) only.
    #
    # `top_dense_score` is measured against whichever language matched best, which
    # for a Tamil query is an aligned Tamil passage - a same-language comparison
    # that scores high on surface similarity whether or not the passage answers
    # the question (AUC 0.489, below chance). Scoring against English instead
    # lifts that to 0.553: real, reproducible, and still not enough to refuse on.
    # Measured at 4,000 docs / 200 queries; see bench_results/MULTILINGUAL.md §4b.
    #
    # Populated whenever an anchor index exists, so `gate_eval` can keep measuring
    # it even though the gate does not currently act on it.
    #
    # None when no anchor index was built, in which case the gate falls back to
    # `top_dense_score` and behaves exactly as before.
    anchor_dense_score: float | None = None

    @property
    def top_score(self) -> float:
        """Fused RRF score of the best hit. Ranking only - not a confidence signal."""
        return self.chunks[0].score if self.chunks else 0.0

    @property
    def top_dense_score(self) -> float:
        """Best raw cosine similarity across returned chunks.

        This is the real relevance signal and the basis for abstention.
        """
        vals = [c.dense_score for c in self.chunks if c.dense_score is not None]
        return max(vals) if vals else 0.0

    @property
    def dense_margin(self) -> float:
        """Gap between best and second-best cosine similarity."""
        vals = sorted(
            (c.dense_score for c in self.chunks if c.dense_score is not None), reverse=True
        )
        if len(vals) < 2:
            return 1.0 if vals else 0.0
        return vals[0] - vals[1]

    @property
    def score_margin(self) -> float:
        """Gap between best and second-best.

        A flat distribution means nothing in the corpus stands out as relevant,
        which is a strong abstention signal independent of absolute score.
        """
        if len(self.chunks) < 2:
            return 1.0 if self.chunks else 0.0
        return self.chunks[0].score - self.chunks[1].score


# --------------------------------------------------------------------------
# Stage 3: guardrails
# --------------------------------------------------------------------------


class RefusalReason(str, Enum):
    OFF_TOPIC = "off_topic"
    UNSAFE = "unsafe"
    INJECTION = "injection"
    # Added by B for the input-gate work. Purely additive - existing members keep
    # their values, so serialized traces and the frontend badge logic stay valid.
    GIBBERISH = "gibberish"
    OUT_OF_SCOPE_INTENT = "out_of_scope_intent"
    LOW_RETRIEVAL_CONFIDENCE = "low_retrieval_confidence"
    UNGROUNDED_GENERATION = "ungrounded_generation"
    TRANSCRIPT_UNCLEAR = "transcript_unclear"
    EMPTY_QUERY = "empty_query"


class GuardrailVerdict(BaseModel):
    allowed: bool = True
    reason: RefusalReason | None = None
    detail: str = ""
    score: float = 0.0

    @classmethod
    def ok(cls, detail: str = "") -> "GuardrailVerdict":
        return cls(allowed=True, detail=detail)

    @classmethod
    def block(
        cls, reason: RefusalReason, detail: str = "", score: float = 0.0
    ) -> "GuardrailVerdict":
        return cls(allowed=False, reason=reason, detail=detail, score=score)


# --------------------------------------------------------------------------
# Stage 4: answer
# --------------------------------------------------------------------------


class Citation(BaseModel):
    chunk_id: str
    text: str
    score: float = 0.0


class AnswerResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
    refusal_reason: RefusalReason | None = None
    query: str = ""
    transcript: Transcript | None = None
    # Per-stage timings, the raw material for the P50/P70/P100 analytics.
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)
    trace_id: str = ""
    path: str = "full"  # full | cached | extractive | fallback
    grounded: bool = True
    degraded: list[str] = Field(default_factory=list)

    @property
    def core_rag_ms(self) -> float:
        """T1 -> T2: transcript in hand to first answer token.

        This is the window the 200ms target is measured against.
        """
        return sum(
            v
            for k, v in self.stage_timings_ms.items()
            if k not in ("stt", "total", "grounding_check")
        )
