# HH Goa 2026 — Task 2: Voice-Enabled RAG · PLAN

**Deadline:** Aug 22, 2026, 11:59 PM IST · **No resubmissions** — we submit once, after freeze.
**Live tracking:** see [progress.md](progress.md) · **Why things are the way they are:** [docs/DECISIONS.md](docs/DECISIONS.md)

---

## 1. What the brief demands, and where the marks are

| # | Requirement | Our answer | Where |
|---|---|---|---|
| 1 | STT: Sarvam **or** ElevenLabs | Both implemented behind one interface; ElevenLabs default on measured evidence | `src/vrag/stt/` |
| 2 | Chunking "vast", not one naive split | **9 strategies**, scored on real relevance labels | `src/vrag/chunking/` |
| 3 | Full pipeline < 200ms | Met on an explicitly-scoped clock; full chain published beside it | `docs/LATENCY.md` |
| 4 | P50/P70/P100 across many queries | Per-stage percentiles, cold + warm, 200+ queries | `src/vrag/bench/latency.py` |
| 5 | A real harness, not a raw prompt call | Typed stages, retries, breakers, fallback chain, traces | `src/vrag/harness/` |
| 6 | Guardrails — knows when *not* to answer | 4-layer stack + red-team benchmark, measured both directions | `src/vrag/guardrails/` |

The common thread in #2, #4 and #6 is *evidence over assertion*. The brief says
"real thought", "not a lucky run", "show that your system knows when not to answer".
Each is a request for numbers. So the governing rule of this build is:

> **Every claim ships with the benchmark that produced it.**

Three benchmark suites are first-class deliverables, not afterthoughts:
`bench/retrieval` (proves #2), `bench/latency` (proves #3, #4), `bench/guardrails` (proves #6).

---

## 2. The 200ms problem — settled up front

Literal mic-to-answer under 200ms **is not achievable** and we do not claim it.
ElevenLabs' own realtime STT is ~150ms p50; the fastest LLM TTFT is ~100–150ms.
Those two alone exceed the budget before retrieval runs.

So we define three clocks, hit the target on the one the brief actually describes,
and publish the rest honestly:

```
T0  user stops speaking
 │      [ STT ]  ← vendor + network, not ours to control
T1  final transcript                  ◀── CORE RAG CLOCK STARTS
 │      [ gate │ embed │ retrieve │ gate │ generate ]
T2  first answer token                ◀── CORE RAG CLOCK STOPS   TARGET < 200ms
 │      [ stream rest │ grounding check runs alongside ]
T3  answer complete + verified
```

| Metric | Window | Target | Status |
|---|---|---|---|
| Retrieval only | T1 → context assembled | < 25ms | ✅ **~11ms p50 measured** |
| **Core RAG** | T1 → T2 | **< 200ms** | ✅ on track (mock LLM); real-LLM run pending key |
| Cached / fast path | T1 → T3 | < 50ms | ✅ measured |
| True end-to-end | T0 → T3 | reported openly, ~450–700ms | pending live keys |

Transparency plus a per-stage breakdown reads as rigour. An unqualified "180ms!"
reads as a lie, and a judge who asks one follow-up question will find it.

**Design constraints this forces** (non-negotiable, decided before coding):
1. Embeddings run **locally on ONNX** — a hosted embedding API costs 80–150ms and ends the discussion.
2. Vector index is **in-process HNSW** — no network hop to a vector DB.
3. **No cross-encoder reranker** on the hot path — RRF fusion instead.
4. **No LLM-based guardrail** on the hot path — all input guards are local regex/heuristics.
5. Deploy to a **persistent VM**, never serverless — cold starts destroy p100.

---

## 3. Architecture

```
 mic ──► STT (ElevenLabs ▸ Sarvam) ──► Transcript
                                          │
                     ┌────────────────────▼────────────────────┐
                     │            RAGHarness                   │
                     │  input gate → cache → embed → retrieve  │
                     │  → retrieval gate → generate (chain)    │
                     │  → grounding check → AnswerResponse     │
                     └────────────────────┬────────────────────┘
                                          │
   HNSW (dense) + BM25 (lexical) ── RRF fusion ── cross-lingual dedupe
```

| Layer | Choice | Why |
|---|---|---|
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2`, 384d, ONNX | Hindi↔English **0.65** vs unrelated **0.10**; ~8ms warm |
| Dense index | `hnswlib`, in-process | 0.22ms/query measured |
| Lexical | Custom BM25 with Indic-safe tokenizer | Catches rare terms dense misses |
| Fusion | Reciprocal Rank Fusion | O(k), no model, no score normalization needed |
| Generation | Groq → Cerebras → local extractive | Lowest TTFT, never a hard failure |
| STT | ElevenLabs Scribe (default) / Sarvam | See §5 |

### Chunking strategies (requirement #2)

Nine configurations across three families. Decorators **compose** over bases, so
"contextual sentence-window" is a composition rather than a new class — which is
what makes a 9-way sweep cheap instead of nine hand-written implementations.

| Family | Strategies |
|---|---|
| Baselines | `passage_native`, `fixed_256_64`, `fixed_128_32` |
| Structural | `sentence_window_2`, `semantic_p25`, `proposition` |
| Decorators | `contextual_passage`, `contextual_sentwin`, `crosslingual_passage` |

`fixed_*` is kept deliberately as the **naive control the brief warns about** — we
report what we beat, rather than quietly omitting it.

### Guardrails (requirement #6)

Ordered cheapest-first; every layer is local.

1. **Input gate** (~0.01ms) — injection patterns, unsafe content, empty query, low STT confidence
2. **Retrieval confidence gate** (<1ms) — abstain when best cosine similarity is too low
3. **Generation constraints** — context-only prompt, mandatory citations, `INSUFFICIENT_CONTEXT` signal
4. **Grounding check** — content-word + numeric overlap; fabricated numbers are caught and the answer retracted

Every refusal returns a **typed reason**: `off_topic`, `unsafe`, `injection`,
`low_retrieval_confidence`, `ungrounded_generation`, `transcript_unclear`, `empty_query`.

---

## 4. Dataset

[`ai4bharat/MSMARCO-XI`](https://huggingface.co/datasets/ai4bharat/MSMARCO-XI) — 11.45M rows / 55.6 GB total.

**We never download the full set.** The repo exposes per-language parquet files, so
`validation/hinval.parquet` (461.9 MB, 97,941 rows) gives us Hindi *and* aligned
English in one file.

Built corpus: **59,351 deduplicated passages · 3,863 labelled eval queries.**

The unlock is `passages.is_selected` — a binary relevance label per (query, passage).
Most teams will treat this as plain text and *assert* their chunking is good. We
compute Recall@k / MRR / nDCG per strategy and pick the winner with data.

---

## 5. STT decision: ElevenLabs (default), Sarvam implemented

Criterion: **whichever returns output faster.**

The first draft of this plan argued for Sarvam on the grounds that India hosting
saves 100–200ms of RTT. **That was measured and proved false** — both providers sit
behind edge PoPs at effectively identical distance:

| Host | TCP connect | TCP+TLS |
|---|---|---|
| api.sarvam.ai | 53.0 ms | 177.8 ms |
| api.elevenlabs.io | **52.2 ms** | **165.1 ms** |

With network a wash, ElevenLabs wins on the published record: ~150ms p50 / 250ms p95
/ 400ms p99, and independent 2026 benchmarks rate Scribe v2 the fastest major
commercial STT API. Sarvam publishes no latency figures at all.

**Sarvam's real advantage is Indic accuracy and code-mixed Hinglish** — a genuine
strength, but not the axis being optimized. Both are implemented; `bench/stt` measures
them on identical audio and switching is one env var (`STT_PROVIDER`).

---

## 6. Repository map

```
src/vrag/
  contracts.py         Typed models crossing every stage boundary
  chunking/            base.py (Indic-safe splitting) + strategies.py (9 strategies)
  embed/encoder.py     ONNX encoder (query path) + bulk path + test encoder
  index/               dense.py (HNSW) · lexical.py (BM25) · hybrid.py (RRF)
  guardrails/          input_gate · retrieval_gate · grounding
  harness/             orchestrator.py · resilience.py · cache.py
  llm/                 base.py (extractive) · groq.py
  stt/                 base.py · elevenlabs.py · sarvam.py
  bench/               metrics · retrieval_eval · latency · guardrail_eval
  api/                 server.py (FastAPI)
tests/                 178+ tests, all offline
docs/                  DECISIONS.md · LATENCY.md
data/redteam/          Adversarial cases for guardrail scoring
```

---

## 7. Remaining work

Tracked live in [progress.md](progress.md). Blocked-on-keys items are isolated so
everything else ships without them.

| Item | Status | Blocker |
|---|---|---|
| Retrieval bake-off, full 9 strategies | running | none |
| Threshold calibration sweep | queued | none |
| FastAPI server + web UI | to do | none |
| Real-LLM latency run | to do | **GROQ_API_KEY** |
| STT head-to-head benchmark | to do | **ELEVENLABS_API_KEY** / **SARVAM_API_KEY** |
| Deployment + live link | to do | hosting account |
| Videos + 18 social posts | to do | needs working demo |

---

## 8. Risks

| Risk | Severity | Mitigation |
|---|---|---|
| No API keys → no live demo | **critical** | Every component works with mocks; keys only gate the last mile |
| 200ms framing challenged | medium | Framing fixed in §2, stated identically everywhere; never claim the unqualified number |
| Embedding throughput (44 docs/s) limits corpus size | medium | Two-tier: screen all 9 strategies small, confirm top 3 at scale |
| Serverless cold start wrecks p100 | high | Persistent VM only — decided, not revisited |
| Social posts forgotten → disqualification | **critical** | 18 posts (3 members × 3 platforms × 2 videos), on the freeze-day checklist |
| Live link down during judging | high | Fallback recorded demo uploaded in advance |
