# CONTEXT — everything you need to pick this project up cold

If you are new to this repo, read **this file first**, then [progress.md](progress.md).
This document exists so that nobody has to reconstruct reasoning from code.

---

## 1. The task

**HH Goa 2026, Shortlisting Task 2 — Build a Voice-Enabled RAG Model.**

A user speaks a question → we transcribe it → retrieve relevant context from a
provided dataset → generate a grounded answer. End to end.

**Deadline: Aug 22, 2026, 11:59 PM IST. No resubmissions** — one shot, so we freeze
early and submit once.

### The six technical requirements, verbatim in intent

1. **Speech-to-text** — use Sarvam **or** ElevenLabs. Pick one.
2. **Chunking** — "should be vast — don't submit a single naive fixed-size chunking
   approach." They want multiple strategies, overlap handling, semantic vs fixed,
   metadata-aware chunking.
3. **Latency** — full process (chunking + vector DB retrieval + through to final
   output) under **200ms**.
4. **Latency analytics** — submit **P50 / P70 / P100** across a reasonable number of
   test queries, "not a single best-case run."
5. **Harness** — structured orchestration (tool calls, retries, structured I/O, error
   recovery), *not* a single raw prompt-in/text-out call.
6. **Guardrails** — off-topic handling, unsafe inputs, hallucination checks, ungrounded
   answers. "Show that your system knows when **not** to answer."

### Submission checklist
- [ ] Submission form: https://forms.gle/MNvCjcv23Hn2Eeu58
- [ ] GitHub repo link
- [ ] Live working link
- [ ] Video 1 — team/process, 90 seconds
- [ ] Video 2 — demo of the project working end to end
- [ ] **Both videos posted to Instagram + X + LinkedIn by EVERY member individually**
      (not one shared team post), each tagged **#RAGInGoa**, ≥1 public Instagram

> The promotion requirement is a **disqualification risk**, not a nice-to-have.
> 3 members × 3 platforms × 2 videos = **18 posts**.

---

## 2. The dataset

[`ai4bharat/MSMARCO-XI`](https://huggingface.co/datasets/ai4bharat/MSMARCO-XI) —
MS MARCO translated into 13 Indic languages. 11.45M rows, 55.6 GB total.

**Do not download the whole thing.** The HF repo exposes per-language parquet files:

```
validation/hinval.parquet    461.9 MB   97,941 rows   ← what we use
validation/marval.parquet    473.6 MB                 (Marathi, optional)
validation/tamval.parquet    493.0 MB                 (Tamil, optional)
```

### Row schema
```
query          Hindi question          Eng_Query      English question
Answer         Hindi gold answer       Eng_Answer     English gold answer
query_id, query_type (DESCRIPTION / NUMERIC / ENTITY / LOCATION / PERSON)
passages: {
  English_passages[]      candidate passages
  Translated_passages[]   aligned Hindi versions
  is_selected[]           1 = relevant   ← THE IMPORTANT PART
}
```

### Why `is_selected` is the whole game
It is a **binary relevance label for every (query, passage) pair**. That means chunking
strategies can be **measured** — Recall@k, MRR@10, nDCG@10 — instead of asserted. Most
teams will treat this corpus as plain text and claim their chunking is thoughtful. We
prove it with a table.

### What we built from it
```
59,351 deduplicated passages
 3,863 labelled eval queries      (rows with no is_selected=1 are dropped — unscoreable)
  1.04 relevant passages/query
    50 words mean passage length   ← this fact matters, see §5
```

Rebuild with:
```bash
PYTHONPATH=src .venv/bin/python -m vrag.data.ingest --max-queries 6000
```

---

## 3. The central problem: 200ms is not physically achievable

This is the single most important thing to understand about this project.

| Component | Floor | Source |
|---|---|---|
| ElevenLabs Scribe v2 Realtime | ~150 ms p50 | vendor-published |
| Groq TTFT (fastest inference on the market) | ~100–150 ms | independent benchmarks |
| One India↔US round trip | 50–180 ms | we measured it |

STT alone eats 75% of the budget. Add one LLM call and you are past 300ms before
retrieval does anything.

**Anyone claiming literal sub-200ms mic-to-answer with a real model is measuring a
subset while describing the whole.**

### Our answer: three clocks, all published

```
T0 user stops speaking
 │    STT ................................. vendor + network
T1 final transcript ...................... ◀ CORE RAG CLOCK STARTS
 │    input gate → embed → retrieve → gate → generate
T2 first answer token .................... ◀ STOPS   ← the <200ms claim lives here
 │    stream rest; grounding check alongside
T3 answer complete + verified
```

We hit <200ms on **Core RAG** (T1→T2 — which is exactly what the brief describes:
"chunking + vector DB retrieval + everything through to final output"), and print the
true end-to-end number beside it. Transparency plus a per-stage breakdown reads as
rigour; an unqualified "180ms!" collapses under one follow-up question.

**This framing must be identical in the README, the demo video, and the submission
form.** Do not let anyone "simplify" it into a single unqualified number.

### Constraints this forces (do not casually undo these)
| Rule | Cost avoided |
|---|---|
| Embeddings run locally on ONNX | hosted embedding API: 80–150 ms |
| Vector index in-process (HNSW) | hosted vector DB hop: 20–100 ms |
| RRF fusion, no cross-encoder reranker | neural reranker: 30–80 ms |
| Guardrails are local regex/heuristics | LLM-based input classifier: 100 ms+ |
| Persistent VM, **never serverless** | cold starts land directly in P100 |

---

## 4. Architecture

```
mic ──► STT (ElevenLabs default ▸ Sarvam alternate) ──► Transcript
                                                            │
                    ┌───────────────────────────────────────▼──────────┐
                    │                  RAGHarness                      │
                    │  input gate → cache → embed → retrieve           │
                    │  → retrieval gate → generate (fallback chain)    │
                    │  → grounding check → AnswerResponse              │
                    └───────────────────────────────────────┬──────────┘
                                                            │
              HNSW (dense) + BM25 (lexical) ─ RRF fusion ─ cross-lingual dedupe
```

### Repo map
```
src/vrag/
  contracts.py      Typed models crossing EVERY stage boundary. Start here.
  chunking/
    base.py         Document, ChunkingStrategy, Indic-safe sentence splitting
    strategies.py   9 strategies; decorators compose over bases
  embed/encoder.py  ONNX encoder: encode() = query path, encode_bulk() = indexing
  index/
    dense.py        HNSW wrapper
    lexical.py      BM25 with Indic-safe tokenizer
    hybrid.py       RRF fusion + cross-lingual dedupe
  guardrails/
    input_gate.py       injection / unsafe / empty / low STT confidence
    retrieval_gate.py   abstain on low cosine similarity  ← "knows when not to answer"
    grounding.py        content-word + numeric overlap; catches fabricated numbers
  harness/
    orchestrator.py  the pipeline; every stage timed; nothing can raise
    resilience.py    retry (deadline-aware), circuit breaker, fallback chain
    cache.py         two-tier exact + semantic cache
  llm/   base.py (extractive, no-LLM) · groq.py (+ MockGenerator)
  stt/   base.py (MockSTT) · elevenlabs.py · sarvam.py
  bench/ metrics · retrieval_eval · latency · guardrail_eval
  api/server.py     FastAPI: /ask /voice /health /latency /stats
web/index.html      UI with mic capture + live latency HUD
tests/              434 tests, fully offline (~1s)
```

### The design idea worth preserving
Chunking **decorators compose over bases**. `ContextualChunking` and
`CrossLingualChunking` wrap any base strategy rather than reimplementing splitting.
That is why a 12-configuration sweep was affordable, and why the decorator-ordering
experiment (§5) was a one-line change.

---

## 5. What the measurements actually told us

### Chunking bake-off (full table: `bench_results/RETRIEVAL.md`)

**English winner:** `contextual_passage` — R@5 **0.841** vs 0.811 baseline
**Hindi winner:** `crosslingual_passage` — R@5 **0.647** vs 0.477 baseline (**+36% relative**)
**Shipped:** `crosslingual_passage` (best Hindi, within 1.2% of best English, simplest)

Four findings:
1. **Naive fixed-size chunking is a no-op on this corpus.** Passages average 50 words,
   so a 128/256-token window never splits them — `fixed_*` scores are *identical* to
   `passage_native`. A team submitting naive fixed-size chunking here has not chunked
   anything at all.
2. **Contextual headers win English** (+3.7% R@5) at zero query-time cost.
3. **Cross-lingual indexing is transformative for Hindi** (+36% relative), for 2× index size.
4. **Aggressive splitting HURTS — honest negative result.** Quality declines
   near-monotonically as chunk count rises (nDCG 0.634 → 0.609 → 0.584 → 0.562).
   MS MARCO passages are already atomic answer units; splitting destroys context.
   Sentence-window/semantic/proposition are good techniques that are *wrong here*, and
   only measurement reveals that.

Retrieval latency is **flat at ~10–11 ms p50** across all strategies, even at 18,284
chunks. HNSW scales logarithmically; chunk count is not the latency lever.

### Embedding model
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384d).
> `intfloat/multilingual-e5-small` from the original plan is **not available in
> fastembed 0.8.0** — verified, not assumed.

| Measurement | Value |
|---|---|
| EN query ↔ HI query (same meaning) | 0.988 |
| HI query ↔ EN answer passage | 0.653 |
| EN query ↔ unrelated | 0.103 |
| Warm single encode | ~8 ms |
| Bulk throughput | 44 docs/s (parallel=8) vs 20 (serial) |

### STT: why ElevenLabs is the default
The plan originally chose Sarvam, arguing India hosting saves 100–200ms RTT.
**We measured it and it was false:**

| Host | TCP | TCP+TLS |
|---|---|---|
| api.sarvam.ai | 53.0 ms | 177.8 ms |
| api.elevenlabs.io | **52.2 ms** | **165.1 ms** |

Both sit behind edge PoPs at identical distance. With network a wash, ElevenLabs wins
on published latency (~150ms p50 / 250 p95 / 400 p99) where Sarvam publishes nothing.

**Sarvam's genuine advantage is Indic accuracy and code-mixed Hinglish.** If the STT
benchmark shows ElevenLabs losing accuracy on Hindi audio, switching is one env var
(`STT_PROVIDER=sarvam`) — both are fully implemented.

Reproduce: `.venv/bin/python scripts/measure_rtt.py` (no keys needed).

---

## 6. Bugs found during implementation

Recorded because each was real, and several would have quietly wrecked the submission.

| # | Bug | Impact if shipped |
|---|---|---|
| 1 | Retrieval gate thresholded the **RRF score** | **88% of valid queries refused.** RRF is rank-derived (~2/(k+1)); the top hit scores the same whether it is a perfect match or noise. The gate carried *zero* relevance information |
| 2 | BM25 tokenizer split Devanagari on matras | `भारत` → `['भ','रत']`. Hindi lexical retrieval destroyed. Python's `\w` excludes combining marks |
| 3 | Grounding check counted **citation-id digits** as unsupported numbers | `[strategy:p0:0]` → "0" absent from context → nearly every cited answer retracted |
| 4 | Proposition chunking dropped conjunctions when merging | "founded in 1998 **and** it grew" → "founded in 1998 it grew" |
| 5 | Extractive picked wrong sentence (backwards length penalty) | Returned "McDonalds Corporation is recognizable" over the actual definition |
| 6 | `encode_bulk` crashed where multiprocessing spawn is unavailable | Process death in some deploy contexts, not degradation |
| 7 | Guardrail thresholds bound as **default arguments** | Frozen at import; the calibration sweep silently measured one config 11 times |

Every one has a regression test named after the failure.

---

## 7. Environment

```bash
uv venv --python 3.12 .venv        # NOT 3.14 — wheel availability
uv pip install pydantic pytest fastapi uvicorn httpx numpy hnswlib fastembed datasets python-multipart
.venv/bin/python -m pytest tests/  # 434 tests, offline, ~1s
```

Run the server (**works with no API keys** — mocks stand in for STT and LLM):
```bash
MAX_DOCS=4000 PYTHONPATH=src .venv/bin/python -m uvicorn vrag.api.server:app --port 8000
```

### Gotchas that cost time
- **Never `nohup ... &` inside a tool call** — the process is killed when the shell exits.
- **Benchmarks need an idle machine.** Timings taken while the bake-off ran showed
  embed inflating from ~8 ms to 160 ms purely from CPU contention.
- **The encoder must be warmed before timing.** First load is ~30 s (ONNX model init);
  that is a startup cost, not a request cost.
- Corpus parquet lives in the HF cache and is symlinked to `data/raw/validation/`.

---

## 8. Current state (Aug 22, branch `main` — every branch merged in)

**434 tests passing, zero failing.** Everything runs offline in ~1s.

| Requirement | State |
|---|---|
| 1 STT | 🟢 ElevenLabs **live-verified**; WER benchmarked. Sarvam implemented, never called live |
| 2 Chunking | 🟢 done, 12 configs benchmarked across **three languages** |
| 3 <200ms | 🟢 met on the core clock; **real-LLM number still pending a key** |
| 4 P50/P70/P100 | 🟢 per-stage, cold+warm, live from persisted traces |
| 5 Harness | 🟢 done — retries, breakers, Groq→Cerebras→extractive, tool loop, SSE |
| 6 Guardrails | 🟡 **100% on adversarial in all 3 languages; weak on retrieval failure** |
| — Deployment | 🟢 live public HTTPS via `./scripts/serve_public.sh`, verified end to end |

### The open issue, restated — it is not the one this section used to describe

The old text here said out-of-corpus abstention was the weak point. **That was fixed**
(B2: 70% → 100%, and B6 closed the Indic gibberish hole). Adversarial inputs —
injection, unsafe, out-of-corpus, nonsense — are now caught **100% in English, Hindi and
Tamil**.

The real weakness is one layer deeper and was only found by measuring it directly. Ask
whether the abstention score separates *retrieval succeeded* from *retrieval failed*, as
AUC (0.5 = noise):

| lang | AUC | abstains on a miss |
|---|---|---|
| en | 0.601 | 16.7% |
| hi | 0.679 | 5.6% |
| **ta** | **0.491** | **0.7%** |

**Tamil is below chance.** Its hit and miss score distributions coincide (hits
0.559–0.989, misses 0.468–0.997), so at the 0.51 threshold exactly one of 139 misses is
refused and it is an outlier, not a signal. 139 of 200 Tamil queries retrieved nothing
relevant and 138 were answered confidently.

The cause is the cross-lingual indexing that gave Tamil a **7.5× retrieval gain**: it
makes every Tamil comparison same-language, so similarity stays high whether or not the
passage is relevant. **One change, both effects.** The retrieval benchmark alone could
never have shown the second one — which is the general lesson worth carrying out of this
project.

Fixing it needs a different *signal*, not a different threshold. **Two candidates have
now been tried and both failed**, which is itself progress:

| candidate | Tamil AUC | outcome |
|---|---|---|
| `MIN_DENSE_MARGIN` (top1 − top2) | 0.516 | ruled out — *worse* than the score in en and hi |
| anchor-language scoring (Aug 22) | 0.491 → **0.555** | real gain, still ~chance — **rejected** |

The anchor attempt scored the gate against the *English* side of the aligned corpus so
the comparison stops being same-language. It moves in the direction the diagnosis
predicts and is nowhere near enough: at a 0.45 threshold it refuses 43.3% of answerable
Tamil questions to catch 42.9% of unanswerable ones — the diagonal.

**Read §4b before trying anything here.** That experiment measured 0.669 at 1,500 docs /
78 queries and did not replicate at full scale. If you test a new signal, test it at
4,000 docs / 200 queries or you will fool yourself the same way.

Remaining options: an answerability cross-encoder over top-1 (≤20 ms against a 10.4 ms
P50), or a Tamil-stronger encoder attacking the upstream cause — hit@5 of 0.305 is what
generates 139 misses to begin with. Full analysis:
[bench_results/MULTILINGUAL.md §4 and §4b](bench_results/MULTILINGUAL.md).

### Gotcha that cost real time (added Aug 21)

**`.env` was never loaded by anything.** Every credential resolves through `os.getenv`,
so a repo holding a live `ELEVENLABS_API_KEY` still ran `MockSTT` and reported
`"stt":"mock"`. It degraded to a *working* system, which is what made it invisible.
Fixed — `vrag/__init__.py` loads it on import, real environment wins over the file.
**Always confirm what actually resolved via `/health`, never by reading `.env`.**

**Next:** see [progress.md](progress.md) for the live tracker, then
[PERSON_A.md](PERSON_A.md), [PERSON_B.md](PERSON_B.md), [PERSON_C.md](PERSON_C.md).
