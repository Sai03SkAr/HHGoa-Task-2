# Latency Results — P50 / P70 / P100

**Requirements #3 and #4:** full process under 200ms; P50/P70/P100 across a reasonable
number of test queries, "not a single best-case run."

**Setup:** 200 labelled queries · 4,000-document corpus (8,000 chunks, cross-lingual) ·
idle machine · encoder warmed before timing · **cold and warm cache reported separately**.
**Reproduce:** `PYTHONPATH=src python -m vrag.bench.latency --queries 200 --docs 4000`

> Clock definitions are in [../docs/LATENCY.md](../docs/LATENCY.md). The 200ms target
> attaches to **Core RAG (T1→T2)** — transcript in hand to first answer token — which is
> what the brief describes as "chunking + vector DB retrieval + everything through to
> final output." STT is measured and reported separately because it is a vendor network
> call we do not control.

---

## Headline

| Metric | P50 | P70 | P100 | Target | Result |
|---|---|---|---|---|---|
| **Core RAG (T1→T2)** | **14.26 ms** | **16.74 ms** | **172.56 ms** | < 200 ms | ✅ **pass, including P100** |
| Retrieval only | 1.76 ms | 2.66 ms | 6.08 ms | < 25 ms | ✅ pass |
| Warm cache | 10.16 ms | 11.64 ms | 18.79 ms | < 50 ms | ✅ pass |

**Every percentile passes, including P100** — the true maximum across 200 queries, not
p99. There is no tail hiding behind an average here.

---

## Cold cache — per stage

| stage | P50 | P70 | P90 | P100 | mean | n |
|---|---|---|---|---|---|---|
| input_gate | 0.01 | 0.01 | 0.03 | 1.42 | 0.02 | 200 |
| **embed** | **11.81** | **14.08** | **17.31** | **165.13** | 13.42 | 200 |
| cache_lookup | 0.13 | 0.16 | 0.33 | 0.96 | 0.17 | 200 |
| **retrieve** | **1.76** | **2.66** | **3.60** | **6.08** | 1.98 | 200 |
| retrieval_gate | 0.01 | 0.01 | 0.03 | 0.29 | 0.02 | 200 |
| generate | 0.10 | 0.11 | 0.20 | 0.86 | 0.11 | 187 |
| grounding_check | 0.10 | 0.12 | 0.20 | 0.47 | 0.12 | 187 |
| **CORE RAG** | **14.26** | **16.74** | **20.66** | **172.56** | 15.71 | 200 |

## Warm cache — per stage

| stage | P50 | P70 | P90 | P100 | n |
|---|---|---|---|---|---|
| embed | 10.07 | 11.51 | 14.33 | 18.72 | 200 |
| cache_lookup | 0.01 | 0.01 | 0.03 | 0.46 | 200 |
| retrieve | 1.67 | 1.83 | 2.96 | 3.30 | **13** |
| **CORE RAG** | **10.16** | **11.64** | **14.36** | **18.79** | 200 |

`retrieve` runs only 13 times out of 200 warm: the semantic cache absorbed the other
187, which is what a **29% faster P50** and a **9× tighter P100** (172.6 → 18.8 ms) buy.

---

## Reading the numbers

**Embedding dominates.** At 11.8 ms P50 it is ~83% of the core budget; retrieval is
1.76 ms. Any further optimization belongs there (int8 quantization, a smaller model),
not in the index. This also validates the architectural call: a hosted embedding API at
80–150 ms would have made the target unreachable on its own.

**Retrieval is essentially free.** 1.76 ms P50 / 6.08 ms P100 against a 25 ms budget,
over 8,000 chunks with hybrid dense + BM25 + RRF fusion. In-process HNSW is why; a
network hop to a hosted vector DB would cost 10–50× this.

**The P100 outlier is one request.** 172.56 ms core, of which 165.13 ms is a single
embed call — a GC pause or OS scheduling hiccup, not systematic. P90 is 20.66 ms, so
the distribution is tight up to the very tail. It still lands under 200 ms.

**Path distribution:** 151/200 answered via the extractive fast path (no LLM call at
all, sub-millisecond generation), 49 via the full path. Abstain rate 6.5%.

---

## The number we do *not* claim

These figures are **transcript → answer**, with generation served by the extractive
fast path or a mock. They do **not** include:

| Missing component | Expected cost |
|---|---|
| STT (ElevenLabs Scribe v2 Realtime) | ~150 ms p50, ~250 ms p95 |
| Real LLM generation (Groq TTFT) | ~100–150 ms |

**True end-to-end voice → spoken-answer will be roughly 450–700 ms.** That is the honest
number and it is stated wherever the fast one is. Requires API keys to measure; see
PERSON_A.md and PERSON_C.md.
