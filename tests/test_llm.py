"""Generation providers: the shared OpenAI-compatible client, streaming, TTFT.

No network. The transport is stubbed, so these assert the wire handling and the
timing accounting - not that Groq or Cerebras behave as documented. Groq has since
been exercised against a real key (see PERSON_C.md C1 and TestCitationLabelling
below, whose expectations come from measured model behaviour); Cerebras still has
not.
"""

import io
import time

import pytest

from vrag.contracts import Chunk, RetrievedChunk
from vrag.llm.base import (
    ExtractiveGenerator,
    Generation,
    answer_language,
    build_prompt,
    restore_citations,
)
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


class TestCitationLabelling:
    """Ordinal labels out, real chunk ids back in.

    Measured against gpt-oss-20b (Aug 2026): handed a real chunk id like
    `contextual_passage:p0:0`, the model cites `[p0]` every time, in all three
    languages - 0/6 valid. Told explicitly to copy the id in full, it emits the
    identical truncation. Handed `[1]`, it copies `[1]` and validity is 7/7.
    """

    def test_prompt_shows_ordinals_not_chunk_ids(self):
        ids = [f"contextual_passage:p{i}:0" for i in range(2)]
        cs = [
            RetrievedChunk(chunk=Chunk(chunk_id=cid, text=f"body {i}"), score=0.5)
            for i, cid in enumerate(ids)
        ]
        prompt = build_prompt("what is x", cs)
        assert "[1] body 0" in prompt and "[2] body 1" in prompt
        for cid in ids:
            assert cid not in prompt

    def test_prompt_names_the_answer_language_per_script(self):
        """'Answer in the same language as the question' is an inference, and a
        live model got it wrong - answering an English question in German."""
        assert "Write the answer in English." in build_prompt("what is a corporation", chunks("c"))
        assert "Write the answer in Hindi." in build_prompt("निगम क्या है", chunks("c"))
        assert "Write the answer in Tamil." in build_prompt("நிறுவனம் என்றால் என்ன", chunks("c"))

    def test_romanized_code_mixed_query_answers_in_english(self):
        assert answer_language("mujhe corporation ka definition batao") == "English"

    def test_ordinals_map_back_to_chunk_ids(self):
        cs = chunks("a", "b", "c")
        out = restore_citations("First. [1] Second. [3]", cs)
        assert out == "First. [c0] Second. [c2]"

    def test_full_width_brackets_map_too(self):
        """A live model returned 【1】 on Hindi prompts; ASCII-only would miss it."""
        assert restore_citations("उत्तर।【2】", chunks("a", "b")) == "उत्तर।[c1]"

    def test_out_of_range_ordinal_is_left_alone(self):
        """A citation pointing at a passage the model was never given is a real
        defect. Clamping it would report a clean number for a broken answer."""
        assert restore_citations("Claim. [9]", chunks("a", "b")) == "Claim. [9]"

    def test_non_numeric_brackets_are_untouched(self):
        assert restore_citations("see [note] and [c0]", chunks("a")) == "see [note] and [c0]"

    def test_no_chunks_or_no_text_is_a_no_op(self):
        assert restore_citations("[1]", []) == "[1]"
        assert restore_citations("", chunks("a")) == ""

    def test_generated_text_comes_back_with_chunk_ids(self):
        """End to end through the transport: the model says [1], callers see [c0]."""
        gen = StubStreamer(["The answer. ", "[1]"]).generate_streaming("q", chunks("ctx"))
        assert gen.text == "The answer. [c0]"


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


class TestLiveApiContractRegressions:
    """Three bugs that only a real API key could expose.

    Every one of these passed against a stubbed transport, which is the point:
    the tests asserted the shape we believed the wire had, so they could not
    disagree with the belief. See docs/DECISIONS.md D-013.
    """

    def test_request_sends_a_user_agent(self):
        """urllib defaults to "Python-urllib/3.12"; Groq sits behind Cloudflare,
        which rejects that signature with HTTP 403 "error code: 1010" before the
        request ever reaches the API. The provider chain could never have worked."""
        g = GroqGenerator(api_key="k")
        req = g._request(g._payload("q", [], 10, stream=False))
        ua = req.get_header("User-agent")
        assert ua, "no User-Agent set - Cloudflare will 403 this"
        assert "python-urllib" not in ua.lower()

    def test_reasoning_effort_is_sent(self):
        """gpt-oss models bill a hidden `reasoning` channel against max_tokens.
        At default effort it ate 89-133 of 160 tokens; Devanagari and Tamil
        tokenize less efficiently, so Hindi and Tamil returned EMPTY content
        while English still answered - and an empty generation is treated by the
        orchestrator as the model declining. Every Hindi and Tamil question would
        have been silently refused."""
        g = GroqGenerator(api_key="k")
        assert g._payload("q", [], 160, stream=False).get("reasoning_effort") == "low"

    def test_default_model_is_one_that_exists(self):
        """The previous default, llama-3.3-70b-versatile, 404s on Groq today:
        "does not exist or you do not have access to it". A pinned model id is a
        dependency with no lockfile."""
        from vrag.llm.groq import DEFAULT_MODEL

        assert not DEFAULT_MODEL.startswith("llama-3")
        assert GroqGenerator(api_key="k").model == DEFAULT_MODEL

    def test_extra_params_do_not_leak_between_instances(self):
        a = GroqGenerator(api_key="k")
        a.extra_params["injected"] = True
        assert "injected" not in GroqGenerator(api_key="k").extra_params


class TestFullWidthCitations:
    """A live model answering in Hindi cited as 【psg:1】, not [psg:1]."""

    def test_grounding_strips_full_width_brackets(self):
        from vrag.guardrails.grounding import strip_citations

        assert "psg" not in strip_citations("निगम एक कंपनी है।【psg:1】")
        assert "psg" not in strip_citations("A corporation is a company. [psg:1]")

    def test_answer_eval_counts_full_width_citations(self):
        from vrag.bench.answer_eval import _CITE

        assert _CITE.findall("निगम एक कंपनी है।【psg:1】") == ["【psg:1】"]
        assert _CITE.findall("A corp. [psg:1]") == ["[psg:1]"]
