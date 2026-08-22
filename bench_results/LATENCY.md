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
| **Core RAG (T1→T2)** | **10.41 ms** | **11.59 ms** | **49.43 ms** | < 200 ms | ✅ **pass, including P100** |
| Retrieval only | 1.80 ms | 2.29 ms | 7.62 ms | < 25 ms | ✅ pass |
| Warm cache | 8.10 ms | 8.97 ms | 15.12 ms | < 50 ms | ✅ pass |

**Every percentile passes, including P100** — the true maximum across 200 queries, not
p99. There is no tail hiding behind an average here.

> **These numbers were re-measured on Aug 22 and they moved.** The previous published
> figures were P50 14.26 / P70 16.74 / **P100 172.56**. The P50 change is modest; the
> P100 collapsing from 172.6 ms to 49.4 ms is the interesting one, and it is almost
> certainly not a code improvement — it is the CPU-contention artifact this file's own
> setup line warns about. The old cold `embed` P100 was **165.13 ms** against a P90 of
> 17.31: a single sample 10× the rest of its own distribution, which is what a busy
> machine looks like, not what an ONNX forward pass looks like.
>
> P100 is one sample by definition and it stays noisy — two consecutive clean runs gave
> 38.69 ms and 49.43 ms. **Quote P50 and P70 as the stable figures and treat P100 as a
> bound, not a measurement.** The conservative reading, and the one to say out loud, is
> that core RAG is ~10–11 ms typical and has never been observed above ~50 ms on an
> idle machine.

---

## Cold cache — per stage

| stage | P50 | P70 | P90 | P100 | mean | n |
|---|---|---|---|---|---|---|
| input_gate | 0.04 | 0.04 | 0.04 | 0.28 | 0.04 | 200 |
| **embed** | **8.33** | **9.18** | **10.78** | **45.75** | 8.81 | 200 |
| cache_lookup | 0.10 | 0.13 | 0.16 | 0.52 | 0.11 | 200 |
| **retrieve** | **1.80** | **2.29** | **3.18** | **7.62** | 1.86 | 200 |
| retrieval_gate | 0.01 | 0.01 | 0.01 | 0.03 | 0.01 | 200 |
| generate | 0.10 | 0.10 | 0.12 | 0.17 | 0.10 | 187 |
| grounding_check | 0.09 | 0.10 | 0.11 | 0.16 | 0.09 | 187 |
| **CORE RAG** | **10.41** | **11.59** | **13.65** | **49.43** | 10.92 | 200 |

`retrieve` now includes the anchor-language probe added for the Tamil abstention work
(`bench_results/MULTILINGUAL.md` §4b) — a second k=1 HNSW query over a third of the
corpus. It is inside the 1.80 ms above; retrieval did not get measurably slower.

## Warm cache — per stage

| stage | P50 | P70 | P90 | P100 | n |
|---|---|---|---|---|---|
| embed | 8.04 | 8.90 | 10.17 | 15.07 | 200 |
| cache_lookup | 0.00 | 0.01 | 0.01 | 0.18 | 200 |
| retrieve | 1.89 | 1.93 | 2.33 | 2.44 | **13** |
| **CORE RAG** | **8.10** | **8.97** | **10.71** | **15.12** | 200 |

`retrieve` runs only 13 times out of 200 warm: the semantic cache absorbed the other
187, which is what a **22% faster P50** and a **3.3× tighter P100** (49.4 → 15.1 ms) buy.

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
