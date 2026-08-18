"""Groq generation provider.

Chosen for TTFT: independent 2026 benchmarks put Groq's LPU at the lowest
time-to-first-token of any major provider (~100-150ms). Since we stream and
measure to the *first* token, TTFT is the metric that matters, not throughput.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from vrag.contracts import RetrievedChunk
from vrag.llm.base import SYSTEM_PROMPT, Generation, build_prompt

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "llama-3.3-70b-versatile"


class GroqGenerator:
    name = "groq"

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL, timeout_s: float = 8.0):
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")
        self.model = model
        self.timeout_s = timeout_s

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def generate(self, query: str, chunks: list[RetrievedChunk], max_tokens: int = 160) -> Generation:
        if not self.available:
            raise RuntimeError("GROQ_API_KEY not set")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(query, chunks)},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
        req = urllib.request.Request(
            GROQ_URL,
            data=json.dumps(payload).encode(),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            body = json.loads(r.read())
        dt = (time.perf_counter() - t0) * 1000
        text = body["choices"][0]["message"]["content"].strip()
        usage = body.get("usage", {})
        return Generation(
            text=text,
            provider=f"{self.name}:{self.model}",
            ttft_ms=dt,
            total_ms=dt,
            tokens=usage.get("completion_tokens", 0),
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
