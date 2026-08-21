"""Cerebras generation provider — the second tier of the fallback chain.

`plan.md`, `docs/DECISIONS.md` and `harness/resilience.py` all described the chain
as "Groq -> Cerebras -> local extractive", but only Groq existed. Two providers
that fail independently is the entire point of a fallback chain; with one network
provider, the chain was really "Groq -> extractive", and a Groq outage silently
downgraded every answer to sentence extraction.

Cerebras is OpenAI-compatible and, like Groq, runs on custom inference silicon
with TTFT in the same range - so the fallback is a genuine peer rather than a
slower degraded tier.

**Unverified against the live API.** Written from the documented wire format; no
Cerebras key has been used. The shape is exercised by tests against a stubbed
transport, but treat first live use as the real test.
"""

from __future__ import annotations

from vrag.llm.openai_compat import OpenAICompatGenerator


class CerebrasGenerator(OpenAICompatGenerator):
    name = "cerebras"
    url = "https://api.cerebras.ai/v1/chat/completions"
    default_model = "llama-3.3-70b"
    env_key = "CEREBRAS_API_KEY"
