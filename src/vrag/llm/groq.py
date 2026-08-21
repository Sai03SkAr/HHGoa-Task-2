"""Groq generation provider.

Chosen for TTFT: independent 2026 benchmarks put Groq's LPU at the lowest
time-to-first-token of any major provider (~100-150ms). Since we stream and
measure to the *first* token, TTFT is the metric that matters, not throughput.

The transport, SSE parsing and TTFT accounting live in `openai_compat` and are
shared with Cerebras; this module only pins the endpoint and model.
"""

from __future__ import annotations

import time

from vrag.contracts import RetrievedChunk
from vrag.llm.base import Generation
from vrag.llm.openai_compat import OpenAICompatGenerator

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "llama-3.3-70b-versatile"

# The open question from PERSON_C.md C1: `llama-3.3-70b-versatile` gives better
# answers, `llama-3.1-8b-instant` gives lower TTFT. Still unmeasured - it needs a
# key. Do not settle it by preference; measure both and record it in DECISIONS.md.
FAST_MODEL = "llama-3.1-8b-instant"


class GroqGenerator(OpenAICompatGenerator):
    name = "groq"
    url = GROQ_URL
    default_model = DEFAULT_MODEL
    env_key = "GROQ_API_KEY"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        timeout_s: float = 8.0,
    ):
        # Kept as an explicit signature rather than inherited: `model` was
        # positional here before, and callers rely on that.
        super().__init__(api_key=api_key, model=model, timeout_s=timeout_s)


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
