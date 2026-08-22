# PERSON C — Generation, Harness & Answer Quality

**Scope:** the LLM layer, the orchestration harness, the API server, and answer-quality
measurement. Entirely self-contained — you need one free API key that you get yourself.

**Files you own:** `src/vrag/llm/**` · `src/vrag/harness/**` · `src/vrag/api/server.py` · `src/vrag/bench/latency.py` · `src/vrag/bench/answer_eval.py` · `tests/test_orchestrator.py`, `test_api.py`, `test_llm.py`
**Do not edit:** `src/vrag/contracts.py` (shared, frozen) or anything owned by A/B — see [OWNERSHIP.md](OWNERSHIP.md)

**Read first:** [CONTEXT.md](CONTEXT.md) → [docs/LATENCY.md](docs/LATENCY.md) → `src/vrag/harness/orchestrator.py`

---

## Setup (10 min)

Get your own key — free tier, instant:
**https://console.groq.com** → API Keys

```bash
cp .env.example .env      # add GROQ_API_KEY
.venv/bin/python -m pytest tests/ -p no:warnings   # baseline green
```

Everything already runs with `MockGenerator`, so the pipeline works from minute one.

---

## C1. Wire up real LLM generation (~2 h) — **your critical path**

Right now **every answer comes from `MockGenerator` or the extractive fast path.** From
`bench_results/LATENCY.md`: 151/200 queries answered extractively, 49 via mock.
**No real LLM has ever run in this pipeline.**

`src/vrag/llm/groq.py` is implemented but unverified:

```bash
PYTHONPATH=src .venv/bin/python -c "
from vrag.llm.groq import GroqGenerator
from vrag.contracts import Chunk, RetrievedChunk
g = GroqGenerator()
print('available:', g.available)
cs=[RetrievedChunk(chunk=Chunk(chunk_id='p1',
    text='A corporation is a company or group of people authorized to act as a single legal entity.'), score=0.8)]
print(g.generate('what is a corporation', cs))
"
```

**Choose the model by measurement, not preference:**

| model | tradeoff |
|---|---|
| `llama-3.3-70b-versatile` | better answers, higher TTFT |
| `llama-3.1-8b-instant` | lower TTFT, weaker answers |

Measure TTFT for both and pick with data — this has been an open question since the
original plan. Record the result in `docs/DECISIONS.md`.

**Verify the prompt contract holds** (`SYSTEM_PROMPT` in `src/vrag/llm/base.py`):
- Does the model return `INSUFFICIENT_CONTEXT` when the context genuinely lacks the
  answer? **The harness depends on this signal** — see
  `test_model_insufficient_signal_respected`.
- Does it emit `[chunk_id]` citations in the required format?
- Does it answer **in the question's language** for Hindi queries?

If any fail, fix the prompt and add a test to `tests/test_llm.py`.

---

## C2. Streaming generation and real TTFT (~3 h)

The 200 ms claim is measured to **first token** (T1→T2 in `docs/LATENCY.md`), but
`GroqGenerator` currently blocks for the entire completion before returning. So the
measured `generate` stage is *total* time, not TTFT — **the metric does not yet match the
claim.**

- [ ] Switch to Groq's streaming API (`"stream": true`)
- [ ] Record the **first token's** timestamp as TTFT, separately from total
- [ ] Stream tokens to the client via SSE (`/ask` → `text/event-stream`) — you own
      `server.py`, so this is entirely within your track
- [ ] Keep the grounding check running **after** the first token, in parallel with the
      remaining stream. That is precisely why it sits outside the core clock.

**This is what makes the latency claim correct rather than approximately-right.** Do it
before anyone quotes a real-LLM number.

---

## C3. Real end-to-end latency (~2 h)

We have P50/P70/P100 for core RAG (14.3 / 16.7 / 172.6 ms). We do **not** have it with a
real model in the loop.

```bash
PYTHONPATH=src .venv/bin/python -m vrag.bench.latency --queries 200 --real-llm
```

**Expected: core RAG rises to roughly 150–250 ms once real TTFT is included.** That is the
honest number. Publish it beside the extractive-path number with both clearly labelled.

Update `bench_results/LATENCY.md` — specifically the "the number we do *not* claim"
section, replacing the estimate with your measurement.

Two rules that matter here:
- **Warm the encoder before timing** (the ~30 s ONNX load is a startup cost, not a request
  cost) — `bench/latency.py` already does this.
- **Run on an idle machine.** Contention alone inflated embed from 8 ms to 160 ms in an
  earlier run.

---

## C4. Harness hardening (~3 h)

The orchestrator is solid — 27 tests including failure injection — but three things are
**declared in the docs and not actually built**:

- [ ] **Cerebras as the second provider.** `docs/DECISIONS.md` and the README describe the
      chain as "Groq → Cerebras → extractive", but only Groq exists. Implement
      `src/vrag/llm/cerebras.py` against the same interface (its API is OpenAI-compatible,
      so largely a copy of `groq.py`) — **or correct the docs.**
- [ ] **Tool-calling loop.** `plan.md` describes `search_corpus` / `refine_query` /
      `no_answer` tools with a capped extra hop when retrieval confidence is weak. **Not
      implemented.** Building it strengthens requirement #5 — the brief names "tool calls"
      explicitly — but if you don't build it, **delete the claim.**
- [x] **Test the fallback chain against real failures**, not just mocks: revoke a key, set
      a 1 ms timeout, confirm the circuit breaker opens and the request still returns an
      answer via the extractive tier. See `TestRealProviderResilience` in
      `tests/test_orchestrator.py` — exercises the real `GroqGenerator`/`CerebrasGenerator`
      classes (stubbed transport, no network) against a 401 and a 1ms timeout.
- [ ] **Tune `StageBudgets`** with real timings. `generate_ms = 2500` was chosen before any
      real generation existed.
- [ ] **Persist traces.** They live in memory (`harness.traces`) and die with the process,
      so the deployed `/latency` endpoint resets on every restart. Append JSONL to disk.

> Shipping docs that describe features we don't have is the one failure mode that turns
> good engineering into a credibility problem. Build it or delete it — either is fine.

---

## C5. Answer-quality evaluation (~3 h) — the one dimension we don't measure

We measure retrieval (Recall/MRR/nDCG), latency (P50/P70/P100) and guardrails
(precision/recall). **We do not measure whether the final answers are any good.**

The dataset provides gold answers for free: `Answer` / `Eng_Answer` on every row, already
loaded into `EvalQuery.answer_en` / `answer_hi`.

Build `src/vrag/bench/answer_eval.py`:
- **Token-level F1 and exact match** against the gold answer (the standard MS MARCO metrics)
- **Citation validity** — does every cited `chunk_id` exist, and does it actually support
  the claim?
- **Grounding rate** — how often does the grounding guardrail fire on real LLM output?
  *This is the real hallucination measurement, and it has never run against a real model —
  only against `MockGenerator`, which cannot hallucinate by construction.*
- Compare: extractive fast path vs real LLM · English vs Hindi

Write results to `bench_results/ANSWERS.md`. This closes the last measurement gap and
directly evidences requirement #6's "hallucination checks."

---

## Priority

| # | Task | Status | Note |
|---|---|---|---|
| 1 | C1 real LLM | ⛔ **blocked** | needs `GROQ_API_KEY`; deferred by the team |
| 2 | C2 streaming + TTFT | 🟡 **built, unverified** | code + SSE endpoint done; no key has run it |
| 3 | C3 real end-to-end numbers | ⛔ **blocked** | needs C1 |
| 4 | C5 answer-quality eval | 🟡 **built + run** | extractive baseline measured; real-LLM comparison blocked |
| 5 | C4 harness hardening | ✅ **done** | Cerebras, tool loop, trace persistence, bounded traces |

---

## What was done without a key (Aug 21)

**C4 — complete.**
- **Cerebras implemented** (`llm/cerebras.py`). The chain was documented as
  "Groq → Cerebras → extractive" but only Groq existed, so it was really
  "Groq → extractive" and a Groq outage silently downgraded every answer. Both
  providers are OpenAI-compatible, so transport/SSE/TTFT moved to
  `llm/openai_compat.py` and each provider is now a four-line subclass.
- **Tool-calling loop implemented** (`harness/tools.py`) — typed calls, JSON schemas,
  hop cap, deadline. **Off by default**; engages only in the doubtful retrieval band.
  Note `PERSON_C.md` previously claimed `plan.md` describes these tools — it does not.
- **Traces persisted** (`harness/traces.py`) to JSONL, with size-capped truncation.
  `/latency` reads them by default, so percentiles survive a restart. The in-memory
  list was also **unbounded** — a long-running server leaked in proportion to traffic;
  it is now a bounded deque. A failing sink can no longer fail a request.
- **Fallback chain wired** in `server.py`: Groq → Cerebras → extractive, each tier
  added only when keyed.

**C2 — built, not verified.** `generate_streaming` records the *first* token's
timestamp as `ttft_ms` separately from `total_ms`, and `POST /ask/stream` emits SSE
(`meta` → `token`* → `done`). The grounding check deliberately reports via a
`grounded` flag on `done` rather than withholding the stream — it runs after the first
token, which is exactly why it sits outside the core clock. **No key has ever exercised
the provider streaming path**, so the transport currently re-streams a completed
answer rather than inventing token timings we did not measure.

**C5 — built and run on the extractive path** (`bench/answer_eval.py`): token-F1,
exact match, citation validity, grounding-fire rate, per language.

> ⚠️ **The grounding number is near-vacuous without a key, and that is the point.**
> The extractive path and `MockGenerator` both copy context verbatim, so they are
> grounded by construction and *cannot* hallucinate. The grounding guardrail has
> therefore never faced input capable of failing it. Re-run with `--real-llm` for the
> measurement requirement #6 actually asks for.

**Bug found and fixed in the metric itself:** the danda `।` (U+0964) sits *inside* the
U+0900–U+0D7F block, so a "keep Indic characters" rule preserved it — leaving tokens
like `है।` that can never match a gold `है`. That was a silent systematic penalty on
Hindi only. Regression test: `test_danda_stripped_so_hindi_is_not_penalised`.

**Also picked up from B6:** `server.py` now indexes `INDEX_LANGS` (default `hi,ta`).
It previously defaulted to Hindi alone, so a Tamil question retrieved English passages
only.

## Still owed once a key exists

- **C1**: verify `GroqGenerator` live; measure `llama-3.3-70b-versatile` vs
  `llama-3.1-8b-instant` TTFT and record in `docs/DECISIONS.md`. Confirm the model
  actually emits `INSUFFICIENT_CONTEXT` — `orchestrator.py:276` depends on that exact
  string — and cites `[chunk_id]`, and answers in the question's language.
- **C2 verification**: point `/ask/stream` at real provider streaming.
- **C3**: `--real-llm` latency run. Expect core RAG ≈150–250 ms once real TTFT is in.
- **C5 `--real-llm`**: the actual hallucination rate.
- **C4 leftovers**: tune `StageBudgets.generate_ms` (still 2500 ms, chosen before any
  real generation existed) and test the fallback chain against a revoked key rather
  than a stub.
