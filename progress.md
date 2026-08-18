# Progress Tracker

**Last updated:** Aug 18, 2026 · **Test status:** `..................................                                       [100%]`
Read this file first if you are picking up the project. It records what is done,
what is proven by measurement, what is broken, and what is left.

Companion docs: [plan.md](plan.md) (what & why) · [docs/DECISIONS.md](docs/DECISIONS.md) (decision log)

---

## 0. Quick start

```bash
uv venv --python 3.12 .venv
uv pip install pydantic pytest fastapi uvicorn httpx numpy hnswlib fastembed datasets
.venv/bin/python -m pytest tests/          # 178 tests, fully offline, ~1s
```

Rebuild the corpus (needs the parquet, see §3):
```bash
PYTHONPATH=src .venv/bin/python -m vrag.data.ingest --max-queries 6000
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
| 1 | Speech-to-text | 🟡 code done, unverified | Both providers implemented; **needs an API key to prove** |
| 2 | Chunking (vast) | 🟢 done, running | 9 strategies + labelled bake-off |
| 3 | < 200ms | 🟢 met on core clock | retrieval p50 **10.9ms**; core RAG p50 **0.65ms** (mock LLM) |
| 4 | P50/P70/P100 | 🟢 harness done | per-stage, cold+warm |
| 5 | Harness | 🟢 done | 25 orchestrator tests incl. failure injection |
| 6 | Guardrails | 🟢 done, calibrating | 4 layers, 36-case red-team set |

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
| **Total** | | **178 passing, 0 failing** |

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

### Retrieval (4,000-doc corpus, 200 queries) — partial, run in progress
| Strategy | lang | R@5 | MRR@10 | nDCG@10 | p50 ms |
|---|---|---|---|---|---|
| passage_native | en | 0.811 | 0.535 | 0.634 | 10.9 |
| passage_native | **hi** | **0.477** | 0.307 | 0.383 | 10.8 |
| fixed_256_64 | en | 0.811 | 0.533 | 0.632 | 10.3 |
| fixed_128_32 | en | 0.809 | 0.534 | 0.634 | 10.0 |

**Cross-lingual works:** Hindi queries retrieve English passages at R@5 = 0.477,
versus 0.000 with a non-semantic encoder. The multilingual embedding is doing real work.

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

### Blocked on you (API keys)
| Task | Needs |
|---|---|
| Real-LLM latency numbers | `GROQ_API_KEY` (free tier fine) |
| STT head-to-head benchmark | `ELEVENLABS_API_KEY` and/or `SARVAM_API_KEY` |
| True end-to-end voice demo | STT key |

Put them in `.env` (copy `.env.example`). **Everything else runs without keys** —
mocks stand in for both STT and the LLM, so the full pipeline is testable offline.

### Not blocked
| Task | Status |
|---|---|
| Finish 9-strategy bake-off | running |
| Calibrate abstention threshold (`--sweep`) | queued |
| FastAPI server + `/ask`, `/voice` endpoints | to do |
| Web UI with mic capture + latency HUD | to do |
| Deployment (persistent VM, **not** serverless) | to do |
| Videos + 18 social posts (#RAGInGoa) | to do |

---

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
5. **No real audio tested yet.** STT correctness is unproven until a key exists.
