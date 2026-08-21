# Decision Log

Every non-obvious technical choice, why it was made, and what evidence backs it.
Reverse chronological. **If a decision was later overturned by measurement, that is
recorded here rather than quietly edited away.**

---

## D-009 · Tool-calling loop: built, but OFF by default
**Date:** Aug 21 · **Status:** decided

The brief names "tool calls" under requirement #5 and nothing implemented them.
(`PERSON_C.md` claimed `plan.md` described `search_corpus` / `refine_query` /
`no_answer`; it does not — grep finds no mention. The claim was wrong about our own
docs.) `harness/tools.py` now provides them with typed calls, JSON schemas, a hop cap
and a deadline.

**It is disabled by default,** which is the actual decision. Each hop costs another
retrieval — and a model-driven hop another round trip — against a 200ms core budget.
It is only worth spending where retrieval landed in the doubtful band: above the
abstention threshold, below confident (`tool_loop_weak_below = 0.62`). Everywhere else
it buys nothing and costs latency.

**Two drivers, only one verified.** A deterministic local policy picks the tool from
retrieval scores — fully offline and tested. The model-driven path (a generator
exposing `supports_tools`) is wired but has never run, because no key exists. The tools
are identical either way, so this is real tool calling whose *policy* is local, not a
mock of it.

---

## D-008 · Cerebras implemented as the real second tier
**Date:** Aug 21 · **Status:** decided, unverified against the live API

`plan.md`, this file and `harness/resilience.py` all described the chain as
"Groq → Cerebras → local extractive". **Only Groq existed.** The chain was really
"Groq → extractive", so a Groq outage silently downgraded every answer to sentence
extraction — a documented feature that was not real.

Both providers are OpenAI-compatible, so the transport, SSE parsing and TTFT
accounting moved into `llm/openai_compat.py` and each provider is now a four-line
subclass. Two independent network tiers is the entire point of a fallback chain.

**Unverified:** written from the documented wire format; no Cerebras key has been
used. Tests exercise the shape against a stubbed transport, not the live API.

---

## D-007 · STT provider: ElevenLabs Scribe v2 Realtime (default), Sarvam implemented as alternate
**Date:** Aug 18 · **Status:** decided, pending live confirmation

**Criterion given:** whichever produces output *faster*.

**Original reasoning (WRONG — overturned):** the first plan argued Sarvam wins because
it is India-hosted, saving 100–200ms RTT versus US-hosted ElevenLabs, and called this
the deciding factor.

**Measurement that overturned it** (`scripts/measure_rtt.py`, this machine, Aug 18):

| Host | TCP connect (median of 7) | TCP+TLS |
|---|---|---|
| api.sarvam.ai | 53.0 ms | 177.8 ms |
| api.elevenlabs.io | 52.2 ms | 165.1 ms |
| api.groq.com | 55.2 ms | 119.4 ms |
| google.com (reference) | 51.4 ms | 116.5 ms |

Both providers terminate at edge PoPs with effectively identical proximity. The
geography advantage does not exist. ElevenLabs was in fact marginally faster on
full TLS.

**Decision:** default to **ElevenLabs Scribe v2 Realtime**.
- Network: a wash (measured above)
- Published latency: ElevenLabs ~150ms p50 / 250ms p95 / 400ms p99; Sarvam publishes no figures
- Independent benchmarks rate Scribe v2 the fastest major commercial STT API in 2026

**What Sarvam is still better at:** Indic accuracy and code-mixed Hinglish. That is a
real advantage, but accuracy was not the axis being optimized here.

**Risk / caveat:** a TLS handshake is not a streaming-inference measurement. It refutes
the geography claim but does not by itself prove end-to-end STT is faster. Therefore
both providers are implemented behind `STTProvider`, and `bench/stt` measures them
head-to-head on identical audio. Switching is one env var (`STT_PROVIDER`).

---

## D-006 · Corpus: Hindi validation parquet only (461.9 MB), not the 55.6 GB dataset
**Date:** Aug 18 · **Status:** decided

The HF repo exposes per-language parquet files (`validation/hinval.parquet` etc.),
so we never touch the full 55.6 GB. Hindi validation alone is 461.9 MB and carries
aligned English for every row — a bilingual corpus for the price of one file.
Marathi (473.6 MB) and Tamil (493.0 MB) are drop-in additions if time allows.

---

## D-005 · RRF over a cross-encoder reranker
**Date:** Aug 18 · **Status:** decided

A cross-encoder costs 30–80ms — a third of the entire core-RAG budget. RRF is O(k),
runs in microseconds, needs no model, and fuses two retrievers that fail in
uncorrelated ways. It also consumes *ranks*, so BM25 scores and cosine similarities
never need to be made commensurable.

---

## D-004 · In-process HNSW, not a hosted vector DB
**Date:** Aug 18 · **Status:** decided · **Measured:** 0.22ms query on 1k vectors

A network hop to Pinecone/Qdrant Cloud costs 20–100ms for no benefit at our corpus
size. hnswlib in the app's own address space answers in 1–3ms. HNSW *is* the vector
database, in the same sense SQLite is a database.

---

## D-003 · Embedding model: `paraphrase-multilingual-MiniLM-L12-v2`
**Date:** Aug 18 · **Status:** decided · **Supersedes:** plan's original `multilingual-e5-small`

`intfloat/multilingual-e5-small` is **not available in fastembed 0.8.0** (verified
against `TextEmbedding.list_supported_models()`). Benchmarked the alternative:

| Measurement | Result |
|---|---|
| EN query ↔ HI query (same meaning) | **0.988** |
| HI query ↔ EN answer passage | **0.653** |
| EN query ↔ unrelated content | **0.103** |
| Warm single-query encode | **~8 ms** |

Cross-lingual separation is clean and latency fits the budget. `multilingual-e5-large`
was rejected: 1024d and 2.24 GB, far too slow for a 200ms target.

---

## D-002 · Local ONNX embeddings, never a hosted embedding API
**Date:** Aug 18 · **Status:** decided

A hosted embedding call costs 80–150ms and would exhaust the core-RAG budget before
retrieval even starts. This is a hard architectural constraint, not an optimization.

---

## D-001 · The 200ms target is met on an explicitly-scoped clock
**Date:** Aug 17 · **Status:** decided

Literal mic-to-answer under 200ms is not physically achievable: STT alone is ~150ms
p50 and the fastest LLM TTFT is ~100–150ms. We therefore define three clocks, hit
<200ms on the core RAG window (transcript → first token), and publish the full-chain
number beside it rather than hiding it. See `docs/LATENCY.md`.
