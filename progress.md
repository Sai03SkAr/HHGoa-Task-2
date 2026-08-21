# Progress Tracker

**Last updated:** Aug 20, 2026 (johniton branch, Person A track) · **Test status:** 224 passing, 0 failing
Read this file first if you are picking up the project. It records what is done,
what is proven by measurement, what is broken, and what is left.

Companion docs: [plan.md](plan.md) (what & why) · [docs/DECISIONS.md](docs/DECISIONS.md) (decision log)

---

## 0. Quick start

```bash
uv venv --python 3.12 .venv
uv pip install pydantic pytest fastapi uvicorn httpx numpy hnswlib fastembed datasets
.venv/bin/python -m pytest tests/          # 224 tests, fully offline, ~1s
```

Rebuild the corpus — the parquet symlink that used to be committed pointed at
one contributor's local Mac cache and was removed (see git log); fetch your
own copy first:
```bash
.venv/bin/python -c "from huggingface_hub import hf_hub_download; \
  print(hf_hub_download('ai4bharat/MSMARCO-XI', 'validation/hinval.parquet', repo_type='dataset'))"
PYTHONPATH=src .venv/bin/python -m vrag.data.ingest --parquet <path printed above> --max-queries 6000
```

Run the benchmarks:
```bash
PYTHONPATH=src .venv/bin/python -m vrag.bench.retrieval_eval --queries 200 --docs 4000 --hindi
PYTHONPATH=src .venv/bin/python -m vrag.bench.latency --queries 200
PYTHONPATH=src .venv/bin/python -m vrag.bench.guardrail_eval --sweep
```

---

## 1. Status by requirement

| # | Requirement | Status | Evidence |
|---|---|---|---|
| 1 | Speech-to-text | 🟡 **ElevenLabs live-verified, deploy blocked** | Real key, real API calls (Aug 19-20): correct transcription of English + Hindi speech, request contract confirmed, a real confidence-leak bug found + fixed (non-speech audio was passing the low-confidence gate as a fake transcript), and a real 30-clip WER/latency benchmark run (English 0.034 WER, Hindi 0.245, hi-en 0.587 — see [bench_results/STT.md](bench_results/STT.md) for why hi-en's number overstates real error). Sarvam remains unverified (task only requires picking one). Frontend done. Deployment is genuinely blocked, not just unbuilt: Fly.io and Hugging Face Spaces both require payment on their free container tiers, which the user declined; evaluating card-free alternatives (Koyeb) next. **Still open: no real human mic audio tested (TTS-generated clips only), no live public URL** — see [PERSON_A.md](PERSON_A.md) status table |
| 2 | Chunking (vast) | 🟢 done, running | 9 strategies + labelled bake-off |
| 3 | < 200ms | 🟢 **PASS incl. P100** | core RAG P50 **14.3ms** / P70 16.7 / **P100 172.6ms** |
| 4 | P50/P70/P100 | 🟢 done | per-stage, cold+warm, 200 queries — [bench_results/LATENCY.md](bench_results/LATENCY.md) |
| 5 | Harness | 🟢 done | 27 orchestrator tests incl. failure injection |
| 6 | Guardrails | 🟢 done | EN F1 **0.949** · HI F1 **0.937** · injection/unsafe/out-of-corpus **100%** both languages — [bench_results/GUARDRAILS.md](bench_results/GUARDRAILS.md) |

Legend: 🟢 done · 🟡 partial/blocked · 🔴 not started

---

## 2. What is built (all tested)

| Module | Purpose | Tests |
|---|---|---|
| `contracts.py` | Typed stage boundaries | 12 |
| `chunking/` | 9 strategies, Indic-safe splitting | 34 |
| `index/` + `embed/` | HNSW, BM25, RRF, ONNX encoder | 31 |
| `bench/metrics.py` | Recall/MRR/nDCG/percentiles | 16 |
| `guardrails/` | input, retrieval, grounding | 33 |
| `harness/resilience,cache` | retry, breaker, semantic cache | 25 |
| `harness/orchestrator.py` | the pipeline | 25 |
| `stt/` (mocked HTTP + live-verified) | ElevenLabs + Sarvam response parsing, error surfacing, confidence mapping | 20 |
| `bench/stt_eval.py` | WER scoring correctness (case/punctuation/Devanagari-safe normalization) | 4 |
| **Total** | | **224 passing, 0 failing** |

---

## 3. Measured results (real, not estimated)

### Corpus
| Metric | Value |
|---|---|
| Source file | `validation/hinval.parquet`, 461.9 MB (not the 55.6 GB full set) |
| Rows in file | 97,941 |
| Deduplicated passages | **59,351** |
| Labelled eval queries | **3,863** |
| Avg relevant passages/query | 1.04 |
| Passage length | mean 50 words / 305 chars |

### Embedding model (`paraphrase-multilingual-MiniLM-L12-v2`)
| Measurement | Value |
|---|---|
| EN query ↔ HI query (same meaning) | **0.988** |
| HI query ↔ EN answer passage | **0.653** |
| EN query ↔ unrelated | **0.103** |
| Warm single encode | **~8 ms** |
| Bulk throughput (parallel=8) | **44 docs/sec** (20/sec single-process) |

### Retrieval bake-off — COMPLETE (4,000 docs · 200 queries · 9 strategies)
Full table and analysis: [bench_results/RETRIEVAL.md](bench_results/RETRIEVAL.md)

**English — winner: `contextual_passage`**
| strategy | R@5 | MRR@10 | nDCG@10 | chunks |
|---|---|---|---|---|
| **contextual_passage** | **0.841** | **0.551** | **0.643** | 4,000 |
| crosslingual_passage | 0.821 | 0.541 | 0.639 | 8,000 |
| passage_native *(baseline)* | 0.811 | 0.535 | 0.634 | 4,000 |
| fixed_256_64 *(naive control)* | 0.811 | 0.533 | 0.632 | 4,000 |
| sentence_window_2 | 0.764 | 0.480 | 0.584 | 14,665 |
| proposition | 0.734 | 0.449 | 0.562 | 18,284 |

**Hindi (cross-lingual) — winner: `crosslingual_passage`**
| strategy | R@5 | MRR@10 | nDCG@10 |
|---|---|---|---|
| **crosslingual_passage** | **0.647** | **0.396** | **0.481** |
| contextual_passage | 0.487 | 0.299 | 0.375 |
| passage_native *(baseline)* | 0.477 | 0.307 | 0.383 |

**Four findings:**
1. **Naive fixed-size chunking is a no-op here.** Passages average 50 words, so a
   128/256-token window never splits them — scores are identical to passage_native.
2. **Contextual headers win English** (+3.7% R@5) at zero query-time cost.
3. **Cross-lingual indexing is transformative for Hindi** (+36% relative R@5), for 2× index size.
4. **Aggressive splitting hurts — honest negative result.** Quality declines
   near-monotonically as chunk count rises (0.634 → 0.609 → 0.584 → 0.562 nDCG).
   MS MARCO passages are already atomic answer units; splitting destroys useful context.

Latency is flat at **~10–11 ms p50** across all strategies, even at 18,284 chunks.

### Network RTT (settles the STT choice)
| Host | TCP | TCP+TLS |
|---|---|---|
| api.sarvam.ai | 53.0 ms | 177.8 ms |
| api.elevenlabs.io | 52.2 ms | 165.1 ms |
| api.groq.com | 55.2 ms | 119.4 ms |

---

## 4. Bugs found and fixed

Recorded because each was a real defect that would have degraded the submission.

| # | Bug | Impact | Fix |
|---|---|---|---|
| 1 | **Retrieval gate thresholded on RRF score** | **88% of valid queries wrongly refused.** RRF is rank-derived (~2/(k+1)); the top hit scores the same whether it is a perfect match or noise — so the gate carried no relevance information at all | Gate now reads raw cosine `dense_score`; regression test `test_ignores_rrf_score_entirely` |
| 2 | **BM25 tokenizer split Devanagari on matras** | `भारत` → `['भ','रत']`; Hindi lexical retrieval effectively destroyed. Python's `\w` excludes combining marks (category Mn/Mc) | Explicit `\u0900-\u0D7F` range covering Devanagari→Malayalam |
| 3 | **Proposition chunking corrupted text on merge** | Dropped the conjunction when re-attaching short fragments: "founded in 1998 **and** it grew" → "founded in 1998 it grew" | Separator-preserving regex split; test asserts exact text fidelity |
| 4 | **Extractive answer picked the wrong sentence** | Length penalty favoured "McDonalds Corporation is recognizable" over the actual definition | Capped length *bonus* + interrogative stopwords |
| 5 | Embedding at 20 docs/sec | Bake-off would take hours | `parallel=8` bulk path → 44 docs/sec (2.2×) |

---

## 5. Corrections to earlier decisions

**STT provider reversed.** The original plan chose Sarvam, arguing India hosting saves
100–200 ms RTT and calling that decisive. **Measurement disproved it** — both providers
are ~52 ms TCP from here. Default switched to ElevenLabs on the speed criterion.
Sarvam remains implemented and is one env var away. See DECISIONS.md D-007.

**Embedding model changed.** Plan specified `intfloat/multilingual-e5-small`; it is not
available in fastembed 0.8.0. Replaced with `paraphrase-multilingual-MiniLM-L12-v2`
after benchmarking cross-lingual quality (D-003).

---

## 6. What is left

Three **independent** technical tracks. Each person owns a disjoint set of files and has
their own API key, so nobody blocks anybody and pushes never conflict.
File map: [OWNERSHIP.md](OWNERSHIP.md)

| File | Scope | Own key | First task |
|---|---|---|---|
| [PERSON_A.md](PERSON_A.md) | STT, frontend, deployment | ElevenLabs + Sarvam | 🟡 STT live-verified + benchmarked, frontend done — **deployment blocked on payment requirements at every free-tier host tried**, see status table in PERSON_A.md |
| [PERSON_B.md](PERSON_B.md) | Chunking, index, guardrails | **none — fully offline** | Out-of-corpus abstention (70% → 90%) |
| [PERSON_C.md](PERSON_C.md) | LLM, harness, API, answer quality | Groq | Wire up a real LLM (never run) |

Non-technical requirements (videos, posts, form): [SUBMISSION.md](SUBMISSION.md)

### Top 3 by value
1. **Out-of-corpus abstention** (B2) — 70% is the weakest measured result, and
   requirement #6 is explicitly what the brief asks us to *show*.
2. **Real LLM generation** (C1) — no real model has ever run in this pipeline; all 200
   benchmark answers came from the extractive path or mocks.
3. **A live public URL** (A5) — the RAG pipeline and STT are both verified against real
   traffic now; the only thing missing for an actual demo link is a container host that's
   both free and doesn't require a payment method. See PERSON_A.md for what's been tried.

## 7. Known limitations

1. **Fixed-size chunking is a no-op on this corpus.** MS MARCO passages average 50
   words, so a 128/256-token window never splits them — which is why `fixed_*` scores
   match `passage_native`. Honest finding; it stays in the table as the control.
2. **Bake-off runs on 4,000 docs, not 59,351** — embedding throughput. Comparison
   between strategies is valid (identical corpus); absolute recall is optimistic.
   Plan: screen all 9 small, confirm top 3 at scale.
3. **Grounding check is lexical**, not entailment-based. Catches fabricated numbers
   and off-context answers; a fluent paraphrase with a subtle factual flip could pass.
4. **Extractive fast path is weak on non-factoid queries** — fine as a fallback, not a
   primary generator.
5. **STT is verified against a real key but not real human speech.** All live testing
   (correctness, the confidence-leak fix, the 30-clip WER benchmark) used TTS-synthesized
   audio — no microphone exists in this environment.
