# PERSON C — Generation, Harness Hardening & Submission

**You own the answer quality and the submission itself.** Retrieval finds the right
passages (proven); nothing yet turns them into a good answer with a real model. You also
own the process video and the final freeze — the last-mile work that determines whether
good engineering actually reaches the judges.

**Read first:** [CONTEXT.md](CONTEXT.md) → [docs/LATENCY.md](docs/LATENCY.md) → `src/vrag/harness/orchestrator.py`
**Your definition of done:** a real LLM answers grounded and cited, measured end to end,
and the submission is filed complete and on time.

---

## C1. Wire up real LLM generation (~2 hours) — **your critical path**

Right now **every answer comes from `MockGenerator` or the extractive fast path.** From
`bench_results/LATENCY.md`: 151/200 queries answered extractively, 49 via mock. **No real
LLM has ever run in this pipeline.**

`src/vrag/llm/groq.py` is implemented but unverified. Get `GROQ_API_KEY` from Person A
(free tier at https://console.groq.com), then:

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

**Then decide the model by measurement, not preference:**

| model | tradeoff |
|---|---|
| `llama-3.3-70b-versatile` | better answers, higher TTFT |
| `llama-3.1-8b-instant` | lower TTFT, weaker answers |

Measure TTFT for both and pick with data — that has been an open question since the
original plan. Record it in `docs/DECISIONS.md`.

**Verify the prompt contract actually holds** (`SYSTEM_PROMPT` in `src/vrag/llm/base.py`):
- Does the model return `INSUFFICIENT_CONTEXT` when the context genuinely lacks the answer?
  The harness depends on this signal — check `test_model_insufficient_signal_respected`.
- Does it emit `[chunk_id]` citations in the required format?
- Does it answer **in the question's language** for Hindi queries?

If any of these fail, fix the prompt and add a test.

---

## C2. Streaming generation + real TTFT (~3 hours)

Our 200ms claim is measured to **first token** (T1→T2 in `docs/LATENCY.md`), but
`GroqGenerator` currently blocks for the *entire* completion before returning. That means
the measured "generate" stage is total time, not TTFT — **the metric does not yet match
the claim.**

- [ ] Switch to Groq's streaming API (`"stream": true`)
- [ ] Record the timestamp of the **first token** as TTFT, separately from total
- [ ] Stream tokens to the frontend via SSE (`/ask` → `text/event-stream`) so Person A's
      UI can render progressively
- [ ] Keep the grounding check running **after** the first token, in parallel with the
      remaining stream — that is why it sits outside the core clock

**This is what makes the latency claim honest rather than approximately-right.** Do it
before recording any video that quotes a number.

---

## C3. Real end-to-end latency numbers (~2 hours) — **submission deliverable**

Requirement #4 asks for P50/P70/P100 across real queries. We have that for core RAG. We
do **not** have it for the true chain, and the brief's 200ms language refers to the whole
process — so we must be able to state both precisely.

```bash
PYTHONPATH=src .venv/bin/python -m vrag.bench.latency --queries 200 --real-llm
```

Then, with Person A's STT working, produce the **full T0→T3 table**: STT → embed →
retrieve → gate → TTFT → grounding.

**Expected: ~450–700 ms true end-to-end.** That is fine. **Publish it next to the 14.3 ms
core-RAG number and label both clearly.** Do not let anyone quote only the fast one — the
combination of a fast honest number and a slow honest number is far more credible than one
suspiciously round figure.

Update `bench_results/LATENCY.md` and the "we do not claim" section with real measurements.

---

## C4. Harness hardening (~3 hours)

The orchestrator is solid — 27 tests including failure injection — but three things are
declared and not exercised:

- [ ] **Add Cerebras as the second provider.** `docs/DECISIONS.md` and the README both
      describe the chain as "Groq → Cerebras → extractive", but only Groq exists.
      Implement `src/vrag/llm/cerebras.py` against the same interface (its API is
      OpenAI-compatible, so it's largely a copy of `groq.py`), or **correct the docs** if
      we choose not to. Right now they overstate what is built.
- [ ] **Test the fallback chain against real API failures**, not just mocks: revoke a key,
      set a 1 ms timeout, confirm the circuit breaker opens and the request still returns
      an answer via the extractive tier.
- [ ] **Tune `StageBudgets`** with real LLM timings. `generate_ms = 2500` was picked
      before any real generation existed.
- [ ] **Persist traces.** They currently live in memory (`harness.traces`) and die with
      the process, which means the deployed `/latency` endpoint resets on every restart.
      Append JSONL to disk.
- [ ] **Tool-calling loop.** `plan.md` describes `search_corpus` / `refine_query` /
      `no_answer` tools with a capped extra hop when retrieval confidence is weak. This is
      **not implemented.** Either build it (it strengthens requirement #5 — "tool calls"
      is named explicitly in the brief) or remove the claim. Do not ship a doc that
      describes a feature we don't have.

---

## C5. Answer-quality evaluation (~3 hours) — **the one metric we don't have**

We measure retrieval (Recall/MRR/nDCG), latency (P50/P70/P100) and guardrails
(precision/recall). **We do not measure whether the final answers are actually good.**

The dataset gives us gold answers for free: `Answer` / `Eng_Answer` on every row, already
loaded into `EvalQuery.answer_en` / `answer_hi`.

Build `src/vrag/bench/answer_eval.py`:
- Token-level **F1** and **exact match** against the gold answer (standard MS MARCO metrics)
- **Citation validity** — does every cited `chunk_id` exist and actually support the claim?
- **Grounding rate** — how often does the grounding guardrail fire on real LLM output?
  *(This is the real hallucination measurement. It has never run against a real model —
  only against `MockGenerator`, which cannot hallucinate by construction.)*
- Compare: extractive fast path vs real LLM, English vs Hindi

This closes the last measurement gap and directly evidences requirement #6's
"hallucination checks".

---

## C6. Video 1 — team/process, 90 seconds (~3 hours)

Explicitly **process, not product** — Person A's video covers the product.

Strong material, all of it true and documented:
- **We benchmarked instead of guessing.** 12 chunking configurations scored against the
  dataset's own relevance labels, with the naive fixed-size baseline kept in the table as
  the control.
- **We changed our minds when measurement contradicted us.** The plan chose Sarvam because
  India hosting "saves 100–200 ms RTT". We measured it: 53.0 ms vs 52.2 ms — no advantage.
  Default switched to ElevenLabs. (`docs/DECISIONS.md` D-007 records the reversal rather
  than hiding it.)
- **Measurement caught 8 real bugs**, several silent — including an abstention gate keyed
  on rank-derived RRF scores that refused 88% of valid queries while looking perfectly
  reasonable in code review.
- **We refused to overstate the 200 ms number**, and defined three explicit clocks instead.
- 200+ tests, every regression named after the bug it prevents.

Show the terminal: tests passing, a benchmark running, the results tables.

---

## C7. Freeze and submit — **you own this** (~2 hours)

**No resubmissions.** One shot. Freeze **6:00 PM IST on Aug 22**, submit by 11:59 PM.

Pre-submission checklist:
- [ ] `pytest tests/` — all green
- [ ] Live link works **from a phone on mobile data** (not just your laptop/wifi)
- [ ] Mic works on the deployed URL (**HTTPS required** — see PERSON_A.md A5)
- [ ] README numbers match `bench_results/` exactly — no stale figures anywhere
- [ ] `docs/LATENCY.md` framing identical in README, both videos, and the form
- [ ] `.env` **not** committed; no keys in git history (`git log -p | grep -i key`)
- [ ] Both videos uploaded and public
- [ ] **All 18 social posts confirmed with screenshots** (Person A coordinates; you verify)
- [ ] At least one Instagram account public
- [ ] **#RAGInGoa** on every post
- [ ] Form submitted: https://forms.gle/MNvCjcv23Hn2Eeu58

**Also prepare a fallback recorded demo** and upload it in advance. If the live link is
down during judging, that recording is the difference between a working submission and a
dead one.

---

## Priority order

| # | Task | Est. | Why |
|---|---|---|---|
| 1 | C1 real LLM | 2 h | **nothing else here works without it** |
| 2 | C2 streaming + TTFT | 3 h | makes the latency claim actually correct |
| 3 | C3 real end-to-end numbers | 2 h | requirement #4 deliverable |
| 4 | C5 answer quality eval | 3 h | our only unmeasured dimension |
| 5 | C6 process video | 3 h | submission requirement |
| 6 | C4 harness hardening | 3 h | strengthens #5; also fixes overstated docs |
| 7 | **C7 freeze & submit** | 2 h | **absolutely mandatory** |

**If short on time: C1, C2, C3, C6, C7.** C4 and C5 are strengthening; the rest is the
submission itself.

⚠️ **One thing you must not skip in C4** even if you cut the rest: either implement
Cerebras and the tool-calling loop, or **edit the docs to stop claiming them.** Shipping
documentation that describes features we don't have is the one failure mode that turns
good work into a credibility problem.
