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


---

# Scale confirmation (B4) — 20,000 documents

The tables above screen all 12 configurations at 4,000 documents. Comparison between
strategies is valid there (identical corpus for all), but absolute recall is optimistic —
retrieval gets harder as the corpus grows. This is the tier-2 confirmation of the top 3 at
**5× the corpus**.

**Setup:** 20,000 passages · 300 labelled queries · same hybrid retrieval.
**Reproduce:**
```bash
PYTHONPATH=src python -m vrag.bench.retrieval_eval --queries 300 --docs 20000 --hindi \
  --only crosslingual_passage,contextual_passage,crosslingual_contextual
```

| strategy | lang | chunks | R@1 | R@5 | R@20 | MRR@10 | nDCG@10 | p50 ms |
|---|---|---|---|---|---|---|---|---|
| contextual_passage | en | 20,000 | **0.336** | **0.783** | 0.974 | **0.538** | 0.623 | 17.1 |
| crosslingual_contextual | en | 40,000 | 0.335 | 0.772 | 0.971 | 0.533 | 0.623 | 16.0 |
| crosslingual_passage | en | 40,000 | 0.330 | 0.773 | **0.978** | 0.530 | 0.623 | 16.0 |
| **crosslingual_contextual** | **hi** | 40,000 | **0.187** | **0.546** | **0.787** | **0.341** | **0.418** | 21.2 |
| **crosslingual_passage** | **hi** | 40,000 | 0.170 | 0.544 | 0.783 | 0.331 | 0.407 | 21.5 |
| contextual_passage | hi | 20,000 | 0.133 | 0.348 | 0.567 | 0.225 | 0.284 | 11.3 |

## What scaling changed

**1. Absolute scores dropped, as expected.** English nDCG 0.643 → 0.623, Hindi 0.482 →
0.407. The 4,000-document numbers *were* optimistic, exactly as flagged. Reporting both is
the honest thing to do; a submission quoting only the small-corpus figure would be
overstating.

**2. The cross-lingual advantage GREW.** On Hindi, cross-lingual indexing beats
contextual-only by:

| corpus | crosslingual nDCG | contextual nDCG | relative gain |
|---|---|---|---|
| 4,000 docs | 0.482 | 0.375 | **+29%** |
| 20,000 docs | 0.407 | 0.284 | **+43%** |

This is the single most important finding of the scale run. As the corpus grows, a Hindi
query has more English passages to be confused by — so indexing the aligned Hindi text
matters *more*, not less. Without it, Hindi retrieval degrades far faster than English.

**3. English is a three-way tie** (nDCG 0.623 for all three). At 4,000 documents
`contextual_passage` led by 3.7% R@5; at 20,000 that lead has evaporated. The contextual
header helps disambiguate in a small corpus and stops mattering in a large one.

**4. The two cross-lingual variants are equivalent.** `crosslingual_contextual` edges
`crosslingual_passage` on Hindi (0.418 vs 0.407, +2.7%) with English identical — but at
4,000 docs the ranking was reversed (0.468 vs 0.482). A margin that flips sign between
corpus sizes is noise, not signal.

## Shipped configuration — unchanged

```python
CrossLingualChunking(PassageNativeChunking())     # crosslingual_passage
```

Confirmed at 5× scale. Cross-lingual indexing is **essential** and its value increases with
corpus size. The choice between the two cross-lingual variants is within noise, so the
simpler one stays.

## One observation for deployment sizing

Hindi queries at 40,000 chunks showed a **P100 of ~2,200 ms** against a P50 of 21 ms. English
on the same index was 37 ms P100. This is a small number of extreme outliers, not a shifted
distribution — most likely GC pauses or memory pressure at 40k × 384-dim vectors plus the
ONNX runtime on a machine that was also indexing.

It did not appear at 4,000 documents (P100 58 ms) and should be re-measured on the actual
deployment host before sizing memory. Flagged rather than smoothed over, because a 2-second
tail would be very visible in a live demo. **Practical mitigation already in place:** the
semantic cache cut P100 from 172 ms to 18.8 ms on warm traffic in the latency benchmark.
