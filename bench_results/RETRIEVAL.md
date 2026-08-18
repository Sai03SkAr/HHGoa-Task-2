# Chunking Bake-Off — Results

**Requirement #2:** *"Chunking strategy should be vast — don't submit a single naive
fixed-size chunking approach. We want to see real thought put into how the dataset is
split, indexed, and retrieved."*

This is the evidence. Nine strategies, scored against MSMARCO-XI's own
`passages.is_selected` relevance labels — so the shipped configuration is chosen by
measurement, not preference.

**Setup:** 4,000 passages · 200 labelled queries · hybrid retrieval (HNSW + BM25 + RRF)
· `paraphrase-multilingual-MiniLM-L12-v2`
**Reproduce:** `PYTHONPATH=src python -m vrag.bench.retrieval_eval --queries 200 --docs 4000 --hindi`

---

## English queries

| strategy | chunks | R@1 | R@5 | R@20 | MRR@10 | nDCG@10 | p50 ms |
|---|---|---|---|---|---|---|---|
| **contextual_passage** 🏆 | 4,000 | 0.324 | **0.841** | 0.983 | **0.551** | **0.643** | 10.1 |
| crosslingual_passage | 8,000 | **0.329** | 0.821 | **0.988** | 0.541 | 0.639 | 9.7 |
| passage_native *(baseline)* | 4,000 | 0.312 | 0.811 | 0.983 | 0.535 | 0.634 | 10.9 |
| fixed_128_32 *(naive control)* | 4,037 | 0.312 | 0.809 | 0.983 | 0.534 | 0.634 | 10.0 |
| fixed_256_64 *(naive control)* | 4,000 | 0.312 | 0.811 | 0.983 | 0.533 | 0.632 | 10.3 |
| contextual_sentwin | 14,665 | 0.296 | 0.792 | 0.939 | 0.528 | 0.619 | 14.7 |
| semantic_p25 | 7,509 | 0.271 | 0.787 | 0.968 | 0.506 | 0.609 | 10.4 |
| sentence_window_2 | 14,665 | 0.253 | 0.764 | 0.946 | 0.480 | 0.584 | 10.4 |
| proposition | 18,284 | 0.221 | 0.734 | 0.943 | 0.449 | 0.562 | 11.2 |

## Hindi queries (cross-lingual: Hindi question → English passage)

| strategy | chunks | R@1 | R@5 | R@20 | MRR@10 | nDCG@10 | p50 ms |
|---|---|---|---|---|---|---|---|
| **crosslingual_passage** 🏆 | 8,000 | **0.214** | **0.647** | **0.860** | **0.396** | **0.481** | 11.4 |
| contextual_passage | 4,000 | 0.152 | 0.487 | 0.744 | 0.299 | 0.375 | 10.1 |
| passage_native *(baseline)* | 4,000 | 0.168 | 0.477 | 0.740 | 0.307 | 0.383 | 10.8 |
| fixed_128_32 | 4,037 | 0.168 | 0.477 | 0.740 | 0.307 | 0.383 | 10.0 |
| fixed_256_64 | 4,000 | 0.168 | 0.472 | 0.740 | 0.308 | 0.384 | 10.0 |
| contextual_sentwin | 14,665 | 0.150 | 0.463 | 0.624 | 0.287 | 0.361 | 11.5 |
| semantic_p25 | 7,509 | 0.102 | 0.429 | 0.642 | 0.248 | 0.322 | 10.2 |
| sentence_window_2 | 14,665 | 0.124 | 0.397 | 0.602 | 0.248 | 0.307 | 9.9 |
| proposition | 18,284 | 0.117 | 0.386 | 0.583 | 0.238 | 0.297 | 10.8 |

---

## What the numbers actually say

### 1. Naive fixed-size chunking is a **no-op** on this corpus
`fixed_256_64` and `fixed_128_32` score identically to `passage_native`
(R@5 0.811 / 0.809 vs 0.811). MS MARCO passages average **50 words**, so a 128- or
256-token window never splits them — the "chunking strategy" produces exactly one
chunk per passage.

This is worth stating plainly: on this dataset, a team that submits naive fixed-size
chunking has not chunked anything at all. It is why the brief's warning is well aimed,
and why we keep the control in the table instead of quietly dropping it.

### 2. Contextual headers win English (+3.7% R@5)
Prepending `[query_type] | lead sentence` before embedding lifts R@5 from 0.811 to
**0.841** and nDCG from 0.634 to 0.643, at **zero query-time cost** and no extra chunks.
The header disambiguates passages whose meaning depends on context the chunk doesn't
restate.

### 3. Cross-lingual indexing is transformative for Hindi (+36% relative)
Indexing the aligned Hindi text alongside English lifts Hindi R@5 from 0.477 to
**0.647** — the single largest gain in the entire study. Cost: 2× index size
(8,000 vs 4,000 chunks) and ~1ms extra latency.

Without it, a Hindi speaker gets meaningfully worse retrieval than an English speaker
asking the identical question. On an Indic dataset, that gap is the thing most worth
closing.

### 4. Aggressive splitting **hurts** — an honest negative result
`sentence_window_2`, `semantic_p25` and `proposition` all score **below the baseline**,
and the more they split, the worse they do:

| strategy | chunks | nDCG@10 (en) |
|---|---|---|
| passage_native | 4,000 | 0.634 |
| semantic_p25 | 7,509 | 0.609 |
| sentence_window_2 | 14,665 | 0.584 |
| proposition | 18,284 | 0.562 |

A near-monotonic decline in quality as chunk count rises. The cause is corpus
structure: MS MARCO passages are *already* human-curated atomic answer units, so
splitting them destroys context that was doing useful work, and dilutes the embedding
signal across fragments that individually match less well.

These techniques are well-regarded on long documents. They are wrong **here**, and the
measurement is what tells us so — which is the entire point of running a bake-off
rather than picking the most sophisticated-sounding option.

### 5. Latency is flat across strategies
Every configuration answers in **~10–11 ms p50**, well inside the 25 ms retrieval
budget, even at 18,284 chunks. HNSW search scales logarithmically; chunk count is not
the latency lever. (P100 figures in the raw JSON are noisy — those runs shared CPU
with indexing work. See docs/LATENCY.md on measurement hygiene.)

---

## 6. Composition, and why decorator order matters

The two winners optimize different languages, so the obvious move is to compose them.
Because both are *decorators*, that is a composition rather than a tenth implementation
— which is exactly what the architecture was built for. But the result is instructive:

| strategy | nDCG@10 (en) | nDCG@10 (hi) |
|---|---|---|
| `crosslingual_contextual` = CrossLingual(Contextual(Passage)) | **0.651** | 0.468 |
| `contextual_crosslingual` = Contextual(CrossLingual(Passage)) | 0.645 | 0.456 |
| `crosslingual_passage` = CrossLingual(Passage) | 0.643 | **0.482** |

**Order changes the outcome.** `Contextual(CrossLingual(...))` computes *one* header
from the English document and prepends it to the Hindi text too, diluting the Hindi
embedding with foreign-language tokens. Flipping to `CrossLingual(Contextual(...))`
applies the header per-document, so each chunk gets a header in its own language —
recovering roughly half the Hindi loss (0.456 → 0.468) and producing the best English
score of the whole study (0.651).

**But contextual headers still cost Hindi accuracy in every ordering**, because the
header embeds English metadata (`query_type` values like `DESCRIPTION`) no matter which
document supplies the lead sentence.

## Shipped configuration

```python
CrossLingualChunking(PassageNativeChunking())     # crosslingual_passage
```

Chosen because:
- **best Hindi retrieval** (nDCG 0.482) — and on an Indic dataset that is the metric
  that distinguishes this system
- English nDCG 0.643, within **1.2%** of the best configuration measured
- simplest of the candidates, and 8,000 chunks vs 4,000 is an acceptable index cost

`crosslingual_contextual` is the alternative for an English-dominant deployment
(+1.2% English nDCG, −2.9% Hindi). The switch is one line.

That composability is the reason a twelve-configuration sweep was affordable at all.
