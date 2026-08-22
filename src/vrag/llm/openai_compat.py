"""Shared client for OpenAI-compatible chat-completions providers.

Groq and Cerebras expose the same wire format, so the transport, the SSE parsing
and the TTFT accounting live here once and each provider is a three-line subclass.

Why streaming matters here specifically (C2)
--------------------------------------------
The <200ms claim in docs/LATENCY.md is measured to the FIRST token (T1->T2). A
blocking call cannot measure that: it returns once the whole completion is done,
so the recorded `generate` stage is total time, and quoting it against a
first-token target would overstate the latency by however long the answer was.

`generate_streaming` records the timestamp of the first content token as `ttft_ms`
and the completion time as `total_ms`, so the metric matches the claim instead of
approximating it. `generate` is kept as a blocking convenience wrapper.

No new dependencies: urllib, same as the rest of the codebase.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from typing import Iterator

from vrag.contracts import RetrievedChunk
from vrag.llm.base import SYSTEM_PROMPT, Generation, build_prompt, restore_citations


class OpenAICompatGenerator:
    """Base class. Subclasses set `name`, `url`, `default_model`, `env_key`."""

    name = "openai_compat"
    url = ""
    default_model = ""
    env_key = ""

    # Extra body fields merged into every request. Exists for reasoning models,
    # which spend completion tokens on a hidden `reasoning` channel before emitting
    # any `content` at all - see `reasoning_effort` in llm/groq.py.
    extra_params: dict = {}

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 8.0,
        extra_params: dict | None = None,
    ):
        self.api_key = api_key or os.getenv(self.env_key, "")
        self.model = model or self.default_model
        self.timeout_s = timeout_s
        self.extra_params = dict(
            self.extra_params if extra_params is None else extra_params
        )

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    # ---------------- request construction ----------------

    def _payload(
        self, query: str, chunks: list[RetrievedChunk], max_tokens: int, stream: bool
    ) -> dict:
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(query, chunks)},
            ],
            "max_tokens": max_tokens,
            # Deterministic: this is a grounded-extraction task, not a creative one,
            # and a benchmark that cannot be reproduced is not a benchmark.
            "temperature": 0.0,
            "stream": stream,
            **self.extra_params,
        }

    # urllib sends "User-Agent: Python-urllib/3.12" unless told otherwise, and Groq
    # sits behind Cloudflare, which rejects that signature outright:
    #
    #   HTTP 403 — "error code: 1010"  (Cloudflare: banned by browser signature)
    #
    # Not an auth failure and not a Groq error — the request never reached the API.
    # It is also invisible against a stubbed transport, which is why every test
    # passed while the real path could never have worked even once. Any non-default
    # UA is accepted; this one is honest about what is calling.
    USER_AGENT = "vrag/1.0 (+https://github.com/Sai03SkAr/HHGoa-Task-2)"

    def _request(self, payload: dict) -> urllib.request.Request:
        if not self.available:
            raise RuntimeError(f"{self.env_key} not set")
        return urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode(),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "User-Agent": self.USER_AGENT,
            },
        )

    # ---------------- streaming ----------------

    @staticmethod
    def _iter_sse_content(response) -> Iterator[str]:
        """Yield content deltas from an OpenAI-style SSE stream.

        Tolerant by design: keep-alive blanks, comment lines and a malformed chunk
        are skipped rather than raised. A generation that has already produced
        usable text should not be lost to one bad frame - and if nothing is
        produced at all, the caller's fallback chain handles it.
        """
        for raw in response:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            try:
                delta = json.loads(data)["choices"][0].get("delta", {})
            except (ValueError, KeyError, IndexError):
                continue
            piece = delta.get("content")
            if piece:
                yield piece

    def stream(
        self, query: str, chunks: list[RetrievedChunk], max_tokens: int = 160
    ) -> Iterator[str]:
        """Yield content tokens as they arrive."""
        req = self._request(self._payload(query, chunks, max_tokens, stream=True))
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            yield from self._iter_sse_content(r)

    def generate_streaming(
        self, query: str, chunks: list[RetrievedChunk], max_tokens: int = 160
    ) -> Generation:
        """Stream to completion, recording true TTFT separately from total time."""
        t0 = time.perf_counter()
        ttft_ms = 0.0
        parts: list[str] = []
        for piece in self.stream(query, chunks, max_tokens):
            if not parts:
                ttft_ms = (time.perf_counter() - t0) * 1000
            parts.append(piece)
        total_ms = (time.perf_counter() - t0) * 1000
        # Ordinal citations -> real chunk ids. Done here, on both the streaming
        # and blocking paths, so every caller of every OpenAI-compatible provider
        # sees chunk ids and nothing downstream has to know the model was ever
        # shown numbers. See `build_prompt` for why the numbers exist.
        return Generation(
            text=restore_citations("".join(parts).strip(), chunks),
            provider=f"{self.name}:{self.model}",
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            tokens=len(parts),
        )

    # ---------------- blocking ----------------

    def generate(
        self, query: str, chunks: list[RetrievedChunk], max_tokens: int = 160
    ) -> Generation:
        """Blocking completion.

        `ttft_ms` is deliberately set equal to `total_ms` here rather than left at
        0.0: on this path the first token genuinely is not observable, and a 0.0
        would silently flatter any percentile computed over mixed runs.
        """
        req = self._request(self._payload(query, chunks, max_tokens, stream=False))
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            body = json.loads(r.read())
        dt = (time.perf_counter() - t0) * 1000
        text = restore_citations(body["choices"][0]["message"]["content"].strip(), chunks)
        usage = body.get("usage", {})
        return Generation(
            text=text,
            provider=f"{self.name}:{self.model}",
            ttft_ms=dt,
            total_ms=dt,
            tokens=usage.get("completion_tokens", 0),
        )
