# Latency: what we measure, and what we claim

The brief asks for the full process — chunking + vector DB retrieval + everything
through to final output — in **under 200ms**, plus P50/P70/P100 across a reasonable
number of queries.

This document states exactly what our numbers mean. It exists because the honest
answer is more complicated than a single figure, and because a number without a
defined clock is not a measurement.

---

## 1. The literal target is not physically achievable

Not by us, and not by anyone, with a real STT call and a real LLM in the loop:

| Component | Best available latency | Source |
|---|---|---|
| ElevenLabs Scribe v2 Realtime | ~150 ms p50, ~250 ms p95 | vendor-published |
| Groq TTFT (fastest inference) | ~100–150 ms | independent 2026 benchmarks |
| One India↔US network round trip | 50–180 ms | measured, `scripts/measure_rtt.py` |

STT alone consumes about 75% of a 200ms budget. Add one LLM call and the floor is
already past 300 ms before retrieval has done anything at all.

**So we do not claim a literal sub-200ms mic-to-answer number.** Any submission that
does is either measuring a subset of the pipeline while describing the whole, or has
no real model in the loop. We report the subset *and* the whole, clearly labelled.

---

## 2. Three clocks

```
T0 ── user stops speaking
 │
 │   STT finalization ......................... vendor + network (not ours)
 │
T1 ── final transcript available ............. ◀ CORE RAG CLOCK STARTS
 │
 │   input gate ............................... ~0.01 ms
 │   query embedding (local ONNX) ............. ~8 ms
 │   cache lookup ............................. ~0.02 ms
 │   hybrid retrieval (HNSW + BM25 + RRF) ..... ~1–3 ms
 │   retrieval confidence gate ................ <0.01 ms
 │   generation to first token ................ mock <1 ms / Groq ~100–150 ms
 │
T2 ── first answer token ..................... ◀ CORE RAG CLOCK STOPS
 │
 │   remaining tokens stream
 │   grounding check runs alongside ........... ~0.1 ms
 │
T3 ── answer complete and verified
```

| Metric | Window | Target | What it means |
|---|---|---|---|
| **Retrieval only** | T1 → context assembled | < 25 ms | chunking + vector DB retrieval, read literally |
| **Core RAG** | T1 → T2 | **< 200 ms** | the headline number; everything we control |
| **Cached / fast path** | T1 → T3 | < 50 ms | semantic-cache hit or extractive fast path |
| **True end-to-end** | T0 → T3 | reported, not targeted | what the user actually experiences |

The 200ms claim attaches to **Core RAG**, and we always print the end-to-end figure
next to it.

---

## 3. Measured results

Command:
```bash
PYTHONPATH=src .venv/bin/python -m vrag.bench.latency --queries 200 --docs 4000
```

Reported per stage and overall, **cold and warm separately** — a warm-cache-only
number would be exactly the "lucky run" the brief rules out. P100 is the true
maximum, not p99, because that is where degradation actually shows.

Current numbers live in `bench_results/latency.json` and are summarized in
[../progress.md](../progress.md). Retrieval measures **~10–11 ms p50** on a
4,000-document index, against a 25 ms budget.

> **Measurement hygiene:** the encoder is warmed before timing (the one-off ~30 s
> ONNX model load is a startup cost, not a request cost), and benchmarks must be run
> on an otherwise-idle machine. Timings taken while the retrieval bake-off was running
> showed embed inflating from ~8 ms to 160 ms purely from CPU contention.

---

## 4. How the budget is defended

Each of these is an architectural constraint chosen up front, not a later optimization:

| Decision | Cost avoided |
|---|---|
| Local ONNX embeddings | Hosted embedding API: 80–150 ms |
| In-process HNSW | Hosted vector DB round trip: 20–100 ms |
| RRF fusion, no cross-encoder | Neural reranker: 30–80 ms |
| Local regex/heuristic guardrails | LLM-based input classifier: 100 ms+ |
| Grounding check after first token | Would otherwise serialize behind generation |
| Persistent VM, never serverless | Cold start: seconds, and it lands in P100 |

### Degradation, not failure
Each stage has a budget (`StageBudgets`). Exceeding one triggers a defined fallback
rather than blowing the request:

- embedding over budget or failing → **lexical-only retrieval**, request continues
- generation provider failing → **next provider**, then local extractive
- retrieval failing entirely → **typed refusal**, never a 500

Every degradation is recorded in `AnswerResponse.degraded` and surfaces in the trace,
so a fast response that quietly lost dense retrieval is still visible as such.

---

## 5. Reproducing

```bash
# per-stage percentiles, cold + warm
PYTHONPATH=src .venv/bin/python -m vrag.bench.latency --queries 200

# with a real LLM (needs GROQ_API_KEY)
PYTHONPATH=src .venv/bin/python -m vrag.bench.latency --queries 200 --real-llm

# network RTT to each provider (no keys needed)
.venv/bin/python scripts/measure_rtt.py
```

Live percentiles from real traffic are also served at `GET /latency`, computed from
the same trace records the offline benchmark uses — instrumentation and reporting are
one system, so the dashboard cannot drift from the benchmark.
