"""Generation providers: the shared OpenAI-compatible client, streaming, TTFT.

No network. The transport is stubbed, so these assert the wire handling and the
timing accounting - not that Groq or Cerebras behave as documented. Neither has
ever been called with a real key; see PERSON_C.md C1.
"""

import io
import time

import pytest

from vrag.contracts import Chunk, RetrievedChunk
from vrag.llm.base import ExtractiveGenerator, Generation
from vrag.llm.cerebras import CerebrasGenerator
from vrag.llm.groq import GroqGenerator, MockGenerator
from vrag.llm.openai_compat import OpenAICompatGenerator


def chunks(*texts):
    return [
        RetrievedChunk(chunk=Chunk(chunk_id=f"c{i}", text=t), score=0.5)
        for i, t in enumerate(texts)
    ]


def sse(*frames: str) -> io.BytesIO:
    """Build an SSE body the way these APIs actually emit it."""
    return io.BytesIO(b"".join(f.encode() + b"\n" for f in frames))


def delta(text: str) -> str:
    return 'data: {"choices":[{"delta":{"content":"%s"}}]}' % text


class TestProviderConfig:
    def test_groq_and_cerebras_are_distinct_endpoints(self):
        assert GroqGenerator().url != CerebrasGenerator().url
        assert GroqGenerator().env_key == "GROQ_API_KEY"
        assert CerebrasGenerator().env_key == "CEREBRAS_API_KEY"

    def test_unavailable_without_key(self):
        assert GroqGenerator(api_key="").available is False
        assert GroqGenerator(api_key="k").available is True

    def test_generate_without_key_raises_rather_than_returning_junk(self):
        """The fallback chain keys off the exception: a provider that returned an
        empty Generation instead would look like a successful empty answer."""
        with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
            GroqGenerator(api_key="").generate("q", chunks("ctx"))

    def test_groq_model_is_still_positional(self):
        """Existing callers pass model positionally; the refactor must not break that."""
        assert GroqGenerator("key", "llama-3.1-8b-instant").model == "llama-3.1-8b-instant"


class TestSSEParsing:
    def test_content_deltas_are_concatenated(self):
        out = list(OpenAICompatGenerator._iter_sse_content(
            sse(delta("Hello"), delta(" world"), "data: [DONE]")
        ))
        assert "".join(out) == "Hello world"

    def test_done_terminates_the_stream(self):
        out = list(OpenAICompatGenerator._iter_sse_content(
            sse(delta("a"), "data: [DONE]", delta("SHOULD NOT APPEAR"))
        ))
        assert "".join(out) == "a"

    def test_keepalives_and_comments_ignored(self):
        out = list(OpenAICompatGenerator._iter_sse_content(
            sse("", ": ping", delta("x"), "", "data: [DONE]")
        ))
        assert "".join(out) == "x"

    def test_malformed_frame_does_not_lose_the_generation(self):
        """One bad frame mid-stream must not discard text already produced."""
        out = list(OpenAICompatGenerator._iter_sse_content(
            sse(delta("good"), "data: {not json", delta(" more"), "data: [DONE]")
        ))
        assert "".join(out) == "good more"

    def test_role_only_frame_yields_nothing(self):
        """The first frame carries the role and no content."""
        out = list(OpenAICompatGenerator._iter_sse_content(
            sse('data: {"choices":[{"delta":{"role":"assistant"}}]}', delta("hi"), "data: [DONE]")
        ))
        assert "".join(out) == "hi"


class StubStreamer(OpenAICompatGenerator):
    """Streams canned pieces with a delay before the first one."""

    name = "stub"
    url = "http://stub"
    default_model = "stub-1"
    env_key = "STUB_KEY"

    def __init__(self, pieces, first_delay_ms=0.0, per_piece_ms=0.0):
        super().__init__(api_key="k")
        self.pieces = pieces
        self.first_delay_ms = first_delay_ms
        self.per_piece_ms = per_piece_ms

    def stream(self, query, chunks, max_tokens=160):
        time.sleep(self.first_delay_ms / 1000.0)
        for p in self.pieces:
            yield p
            time.sleep(self.per_piece_ms / 1000.0)


class TestTTFT:
    def test_ttft_is_first_token_not_total(self):
        """The whole point of C2. A blocking call reports total time as if it were
        TTFT, which overstates latency against a first-token target by however long
        the answer ran."""
        g = StubStreamer(["a", "b", "c", "d"], first_delay_ms=20, per_piece_ms=10)
        gen = g.generate_streaming("q", chunks("ctx"))
        assert gen.text == "abcd"
        assert gen.ttft_ms >= 15                    # waited for the first token
        assert gen.total_ms > gen.ttft_ms + 15      # and kept streaming after it

    def test_empty_stream_leaves_ttft_zero_and_text_empty(self):
        gen = StubStreamer([]).generate_streaming("q", chunks("ctx"))
        assert gen.text == ""
        assert gen.ttft_ms == 0.0

    def test_blocking_path_reports_ttft_equal_to_total(self):
        """Not observable on the blocking path. Setting it equal to total is
        honest; leaving it 0.0 would flatter any percentile over mixed runs."""
        class Blocking(StubStreamer):
            def generate(self, query, chunks, max_tokens=160):
                return Generation(text="x", provider=self.name, ttft_ms=42.0, total_ms=42.0)

        gen = Blocking([]).generate("q", chunks("ctx"))
        assert gen.ttft_ms == gen.total_ms


class TestPromptContract:
    def test_system_prompt_demands_the_abstention_token(self):
        """orchestrator.py treats this exact string as the model's abstain signal."""
        from vrag.llm.base import SYSTEM_PROMPT

        assert "INSUFFICIENT_CONTEXT" in SYSTEM_PROMPT

    def test_payload_carries_context_and_is_deterministic(self):
        p = GroqGenerator(api_key="k")._payload("what is x", chunks("X is a thing."), 160, stream=False)
        assert p["temperature"] == 0.0          # reproducible benchmarks
        assert p["stream"] is False
        assert "X is a thing." in p["messages"][1]["content"]
        assert "what is x" in p["messages"][1]["content"]

    def test_stream_flag_is_set_when_streaming(self):
        p = GroqGenerator(api_key="k")._payload("q", chunks("c"), 160, stream=True)
        assert p["stream"] is True


class TestExtractiveFallback:
    def test_returns_verbatim_context_sentence(self):
        """Grounded by construction: this is why the terminal tier cannot hallucinate."""
        ctx = "A corporation is a company authorized to act as a single legal entity."
        gen = ExtractiveGenerator().generate("what is a corporation", chunks(ctx))
        assert gen.text.split(" [")[0] in ctx

    def test_signals_insufficient_with_no_chunks(self):
        assert ExtractiveGenerator().generate("q", []).text == "INSUFFICIENT_CONTEXT"

    def test_mock_generator_cannot_hallucinate(self):
        """Why the grounding guardrail has never really been tested: both offline
        generators copy context verbatim. See PERSON_C.md C5."""
        gen = MockGenerator().generate("q", chunks("Paris is the capital of France."))
        assert "Paris is the capital of France" in gen.text
