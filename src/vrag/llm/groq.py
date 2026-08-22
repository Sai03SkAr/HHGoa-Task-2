"""Groq generation provider.

Chosen for TTFT: Groq's LPU has the lowest time-to-first-token of any major
provider. Since we stream and measure to the *first* token, TTFT is the metric
that matters, not throughput. Measured live: **TTFT median 490 ms** streaming
(docs/DECISIONS.md D-013).

The transport, SSE parsing and TTFT accounting live in `openai_compat` and are
shared with Cerebras; this module only pins the endpoint, model and decoding
params.

Two things here were written from documentation and turned out to be wrong the
first time a real key touched them. Both are recorded because the shape of the
mistake matters more than the fix:

  1. The Llama models this file used to default to **no longer exist on Groq.**
     `llama-3.3-70b-versatile` returns 404 "does not exist or you do not have
     access to it". A pinned model id is a dependency with no lockfile.
  2. The current generation of Groq chat models are **reasoning models**, which
     is a different contract from the one this codebase was written against.
     See `reasoning_effort` below.
"""

from __future__ import annotations

import time

from vrag.contracts import RetrievedChunk
from vrag.llm.base import Generation
from vrag.llm.openai_compat import OpenAICompatGenerator

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

# Measured across every chat-capable model the account can actually see
# (`GET /openai/v1/models`), on the real grounded-RAG prompt — see D-013:
#
#   model                 answer   cites   emits exact INSUFFICIENT_CONTEXT
#   openai/gpt-oss-20b     548ms    yes    yes          <- shipped
#   openai/gpt-oss-120b   2335ms    yes    yes
#   groq/compound-mini    1694ms    yes    yes
#   qwen/qwen3.6-27b       442ms    yes    NO - leaks <think> traces into content
#
# gpt-oss-20b is both the fastest usable option and contract-correct, so the
# quality/latency tradeoff this file used to describe does not exist any more:
# the 120b is 4x slower for an identical answer on this task.
DEFAULT_MODEL = "openai/gpt-oss-20b"

# Kept for a deliberate quality-over-latency run; measure before preferring it.
QUALITY_MODEL = "openai/gpt-oss-120b"
FAST_MODEL = "openai/gpt-oss-20b"

# THE non-obvious one. gpt-oss models spend completion tokens on a hidden
# `reasoning` channel before emitting any `content`, and `max_tokens` caps the
# two together. At the default effort, reasoning consumed 89-133 of a 160-token
# budget and the answer was truncated or empty, with `finish_reason: "length"`.
#
# That failed *asymmetrically by language*, which is what made it dangerous:
# Devanagari and Tamil tokenize far less efficiently than Latin script, so
# English still squeezed an answer out while **Hindi and Tamil came back empty** -
# and the orchestrator treats an empty generation as the model declining, so every
# Hindi and Tamil question would have been silently refused by a system that
# looked fine in English.
#
# "low" cuts reasoning to 11-13 tokens, answers all three languages correctly
# with citations, and is *faster* (370-514ms vs 500-640ms). It also fixed a
# quality bug: at default effort the Hindi answer said "निग्रह" for "निगम".
REASONING_EFFORT = "low"


class GroqGenerator(OpenAICompatGenerator):
    name = "groq"
    url = GROQ_URL
    default_model = DEFAULT_MODEL
    env_key = "GROQ_API_KEY"
    extra_params = {"reasoning_effort": REASONING_EFFORT}

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        timeout_s: float = 8.0,
        extra_params: dict | None = None,
    ):
        # Kept as an explicit signature rather than inherited: `model` was
        # positional here before, and callers rely on that.
        super().__init__(
            api_key=api_key, model=model, timeout_s=timeout_s, extra_params=extra_params
        )


class MockGenerator:
    """Deterministic stand-in used by tests and by any run without API keys.

    Echoes a grounded sentence from the context so the full pipeline - including
    the grounding guardrail - can be exercised offline.
    """

    name = "mock"

    def __init__(self, canned: str | None = None, fail: bool = False, delay_ms: float = 0.0):
        self.canned = canned
        self.fail = fail
        self.delay_ms = delay_ms

    def generate(self, query: str, chunks: list[RetrievedChunk], max_tokens: int = 160) -> Generation:
        if self.fail:
            raise RuntimeError("mock generator forced failure")
        if self.delay_ms:
            time.sleep(self.delay_ms / 1000.0)
        if self.canned is not None:
            return Generation(text=self.canned, provider=self.name, ttft_ms=self.delay_ms)
        if not chunks:
            return Generation(text="INSUFFICIENT_CONTEXT", provider=self.name)
        c = chunks[0]
        first = c.chunk.context_text.strip().split(". ")[0]
        return Generation(text=f"{first}. [{c.chunk.chunk_id}]", provider=self.name, ttft_ms=self.delay_ms)
