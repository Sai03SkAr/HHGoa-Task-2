from vrag.contracts import (
    AnswerResponse,
    Chunk,
    GuardrailVerdict,
    RefusalReason,
    RetrievalResult,
    RetrievedChunk,
    Transcript,
)


def _rc(cid: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(chunk=Chunk(chunk_id=cid, text=f"text {cid}"), score=score)


class TestTranscript:
    def test_stt_latency_computed(self):
        t = Transcript(text="hi", audio_end_ms=100.0, final_ms=250.0)
        assert t.stt_latency_ms == 150.0

    def test_stt_latency_none_when_untimed(self):
        assert Transcript(text="hi").stt_latency_ms is None

    def test_confidence_bounds_enforced(self):
        import pytest

        with pytest.raises(Exception):
            Transcript(text="hi", confidence=1.5)


class TestChunk:
    def test_context_prefers_parent(self):
        c = Chunk(chunk_id="c1", text="small", parent_text="the bigger window")
        assert c.context_text == "the bigger window"

    def test_context_falls_back_to_text(self):
        assert Chunk(chunk_id="c1", text="small").context_text == "small"


class TestRetrievalResult:
    def test_top_score_and_margin(self):
        r = RetrievalResult(query="q", chunks=[_rc("a", 0.9), _rc("b", 0.4)])
        assert r.top_score == 0.9
        assert abs(r.score_margin - 0.5) < 1e-9

    def test_empty_result_is_safe(self):
        r = RetrievalResult(query="q")
        assert r.top_score == 0.0
        assert r.score_margin == 0.0

    def test_single_chunk_has_full_margin(self):
        assert RetrievalResult(query="q", chunks=[_rc("a", 0.9)]).score_margin == 1.0


class TestGuardrailVerdict:
    def test_ok_helper(self):
        assert GuardrailVerdict.ok().allowed is True

    def test_block_helper_carries_reason(self):
        v = GuardrailVerdict.block(RefusalReason.UNSAFE, "nope")
        assert v.allowed is False and v.reason == RefusalReason.UNSAFE


class TestAnswerResponse:
    def test_core_rag_excludes_stt_and_total(self):
        a = AnswerResponse(
            answer="x",
            stage_timings_ms={
                "stt": 150.0,
                "embed": 8.0,
                "retrieve": 3.0,
                "generate": 120.0,
                "total": 999.0,
                "grounding_check": 20.0,
            },
        )
        assert a.core_rag_ms == 131.0

    def test_defaults_are_sane(self):
        a = AnswerResponse(answer="x")
        assert a.abstained is False and a.path == "full" and a.grounded is True
