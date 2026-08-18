# B5 — Embedding Performance Investigation

**Question:** embedding is 11.81 ms of the 14.26 ms core-RAG P50 (**83% of the budget**),
and retrieval is only 1.76 ms. Is there anything left to win?

**Answer: no, and it does not matter.** Documented here so nobody re-opens it.

---

## Where the time actually goes

Latency scales with input length, but there is a large fixed floor:

| input | words | p50 |
|---|---|---|
| short query | 4 | 8.23 ms |
| medium query | 4 | 6.84 ms |
| long query | 48 | 24.23 ms |
| Hindi query | 5 | 9.17 ms |

Batching separates fixed cost from marginal cost:

| batch | total p50 | per item |
|---|---|---|
| 1 | 7.91 ms | 7.91 ms |
| 2 | 8.97 ms | 4.49 ms |
| 4 | 13.10 ms | 3.28 ms |
| 8 | 21.63 ms | 2.70 ms |

Marginal cost per additional item is ~2.1 ms, so of the 7.9 ms single-query latency,
**roughly 5.8 ms is fixed per-call overhead** — ONNX session invocation, tokenization
setup and array marshalling — not model compute.

That reframes the problem: the usual advice (quantize the model, shrink the model) targets
the 2.1 ms of compute, not the 5.8 ms that actually dominates.

---

## Options evaluated

| Option | Result |
|---|---|
| **int8 quantization** | **Already applied.** fastembed resolves this model to `qdrant/paraphrase-multilingual-MiniLM-L12-v2-onnx-Q` with `model_file: model_optimized.onnx` — the `-Q` variant *is* the quantized build. Nothing to gain. |
| **Thread tuning** | No effect: `threads=None/1/2/4` → 8.23 / 8.42 / 8.11 / 8.02 ms. Consistent with the cost being fixed overhead rather than parallelizable compute. |
| **Smaller model** | Would trade the cross-lingual ability the system depends on (Hindi↔English 0.653 relevant vs 0.103 unrelated). Not worth it for ~2 ms of compute. |
| **CoreML provider** | Available on this Mac, but irrelevant to a Linux deployment target — optimizing for a provider we will not ship on would be measuring the wrong machine. |
| **Bypassing fastembed for raw onnxruntime** | Could reduce the 5.8 ms Python-side overhead, but requires reimplementing tokenization and pooling. See "why this is closed". |

---

## Why this is closed

**Core RAG is 14.26 ms P50 against a 200 ms target — a 14× margin.** Even P100 (172.56 ms)
passes. Shaving 5 ms off a stage that is already 14× inside budget produces no measurable
product benefit, and reimplementing the tokenizer to get it would add a whole class of
correctness risk (subword handling, Devanagari normalization) to the one component
currently doing the hardest job in the system — bridging Hindi queries to English passages.

The genuine remaining wins are elsewhere:
- **Semantic cache** already cuts P50 to 10.16 ms and P100 to 18.79 ms on warm traffic —
  a 9× tighter tail than any encoder optimization could deliver.
- **Real LLM TTFT (~100–150 ms)** will dominate the budget completely once C1 lands. At
  that point embedding is ~7% of core RAG, not 83%.

**Recommendation: do not optimize embedding further.** Revisit only if the corpus grows
enough that *index build time* (not query latency) becomes the constraint — and note that
the bulk path already runs at 44 docs/s via `encode_bulk(parallel=8)`, 2.2× the serial rate.

---

## Reproduce

```bash
PYTHONPATH=src python /tmp/b5_probe.py      # length + batching breakdown
PYTHONPATH=src python /tmp/b5_threads.py    # thread sweep
```
