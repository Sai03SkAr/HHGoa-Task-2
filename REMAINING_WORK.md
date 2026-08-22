# What Is Left To Be Done

**Updated Aug 22, 2026, 11:55 PM IST. Branch `main`, 484 tests passing, 0 failing.**

Everything in this file is either (a) blocked on a human, (b) blocked on a resource we
do not have, or (c) real engineering that was consciously not attempted before the
deadline. Nothing here is "unknown" — every item says what was tried and what it costs.

Companion docs: [HOW_TO_SUBMIT.md](HOW_TO_SUBMIT.md) · [progress.md](progress.md) ·
[docs/DECISIONS.md](docs/DECISIONS.md) · [bench_results/MULTILINGUAL.md](bench_results/MULTILINGUAL.md)

---

## What closed since the last version of this file

Five items came off the list, and one of them was closed by a **fix that this document
recommended and that turned out not to work**. That is recorded below rather than
quietly replaced.

| item | was | now |
|---|---|---|
| §2.5 citations | validity 0.70–0.93, blamed on prose citations | **1.000** over 28 citations, n=36 — [GENERATION.md](bench_results/GENERATION.md) |
| — (new) | not known to be wrong | an English question was being answered **in German**; 36/36 correct now |
| §2.8 `generate_ms` | 2500, "~6× looser than needed" | **1500**, measured, and the old reasoning was wrong twice over |
| §2.8 hi-en WER | 0.587, "overstates error", unfixed | **0.885 → 0.299** via a real transliteration normalizer |
| §2.8 Dockerfile | never built | **built, booted, answered** — and it could never have worked before |

New in the repo: `src/vrag/bench/generation_eval.py` (a corpus-free generation
benchmark), `src/vrag/bench/translit.py` (Devanagari romanization with schwa deletion),
`bench_results/GENERATION.md`, `bench_results/translit_validation.json`.

---

## PART 1 — Blocked on you

These are the only things standing between the current state and a complete submission.
**None of them moved tonight, and it is now 11:55 PM.** Read the deadline note in
[YOUR_TASKS.md](YOUR_TASKS.md) before doing anything else on this list.

| # | Task | Owner | Time | Blocking? |
|---|---|---|---|---|
| 1 | **18 social posts** (3 people × 3 platforms × 2 videos), all with `#RAGInGoa`, one IG public, screenshots as proof | all three | ~45 min | **YES — disqualification risk** |
| 2 | **Video 1** — team/process, 90 s strictly | one person | ~30 min | **YES** |
| 3 | **Video 2** — working demo | one person | ~30 min | **YES** |
| 4 | **Backup upload of Video 2** somewhere permanent | one person | 5 min | **YES** |
| 5 | **Start `./scripts/serve_public.sh`**, copy URL, don't restart | one person | 5 min + 3.5 min build | **YES** |
| 6 | **Test URL on a phone with mobile data**, and click the mic once | one person | 5 min | **YES** |
| 7 | **Submit the form** | one person | 5 min | **YES** |

Full instructions with the exact demo script and the two sentences that must be said
correctly on camera: **[HOW_TO_SUBMIT.md](HOW_TO_SUBMIT.md)**.

---

## PART 2 — Engineering that is genuinely unfinished

### 2.0 🔴 The corpus is not on this machine — it blocks four items at once

`data/raw/`, `data/corpus/` and `data/index/` are gitignored and absent from a fresh
clone. Rebuilding costs a **~1 GB MSMARCO-XI download (hi + ta) plus ingest and an index
build, roughly 30–45 minutes unattended**:

```bash
python scripts/fetch_corpus_data.py hi ta
PYTHONPATH=src .venv/bin/python -m vrag.data.ingest --max-queries 6000 --extra-langs ta
```

§2.1 step 1, §2.2, §2.3 and §2.4 are **each blocked on nothing else**. A live
`GROQ_API_KEY` alone does not unblock them, and the existing result files cannot be
replayed offline to substitute: `bench_results/gate_discrimination.json` and
`answers_real_llm.json` store **aggregate percentiles only**, with no per-query rows. If
per-query rows had been kept, tonight's four blocked measurements would have been
possible with no corpus at all. **Worth changing in `bench/answer_eval.py` and
`bench/gate_eval.py` regardless of what happens next.**

### 2.1 🔴 Tamil abstention — still the one real open problem

**Status:** two candidate fixes built and measured, both rejected. Not solved. A third
signal now looks promising and is **not yet measured properly**.

Tamil's retrieval-confidence gate is at chance (AUC 0.491). Its hit and miss score
distributions *coincide*, so no threshold value can ever separate them — 139 of 200
Tamil queries retrieve nothing relevant, and 138 are answered confidently.

| candidate | Tamil AUC | verdict |
|---|---|---|
| `MIN_DENSE_MARGIN` (top1 − top2) | 0.516 | ruled out — *worse* than the score in en/hi |
| anchor-language scoring | 0.491 → **0.555** | real gain, still ~chance — **rejected** |

Full write-up: [MULTILINGUAL.md §4b](bench_results/MULTILINGUAL.md).

**The LLM-as-the-gate signal got stronger tonight, and it is still not the measurement.**
On the 9 hand-built cases in `bench/generation_eval.py` the model abstained on **3 of 3
genuinely unanswerable questions and produced 0 false refusals across 36 runs**, in all
three languages. That is a *hint*, not a result: 9 hand-written fixtures with obvious
distractors are nothing like 200 real retrievals, and this project has already been
burned once by a Tamil fix that looked good at small scale
([MULTILINGUAL.md §4b](bench_results/MULTILINGUAL.md)) and did not replicate. **Do not
quote it as evidence.** Treat it as a reason to run the real experiment first.

**Next steps, in order of expected value:**

1. **Measure LLM-as-the-gate properly.** Run `answer_eval --real-llm --no-fast-path` at
   200 queries/language and compute the AUC of *"did the model emit
   INSUFFICIENT_CONTEXT"* against the hit/miss labels. If that beats 0.65, the
   abstention story is solved by routing rather than by a new model. **~30 min of
   compute, needs §2.0 and a Groq key.** Still the single highest-value experiment.
2. **A Tamil-stronger encoder** (LaBSE, IndicBERT family). Attacks the upstream cause:
   Tamil hit@5 is 0.305, and reducing misses is worth more than refusing them better.
   Would likely lift AUC *and* recall together. **~2 hours** including a re-benchmark.
3. **An answerability cross-encoder** over top-1. Budget ≤20 ms against a 10.4 ms P50 —
   a 30 ms reranker quadruples the core clock and breaks requirement #3. Measure before
   shipping.

**Do not** "fix" this by raising the Tamil threshold. It converts silent wrong answers
into an arbitrary mix of refusals and wrong answers. That is not an improvement, it just
moves the damage somewhere less visible.

### 2.2 🟡 `fast_path_score` is principled, not calibrated

`PipelineConfig.fast_path_score = 0.75` decides when to skip the LLM. It is now
correctly a **cosine** threshold (it used to be an RRF value — bug #13, D-010), and the
value is reasoned from the English hit/miss medians, **not measured**.

Calibrating it properly means comparing extractive vs LLM answer quality *per score
band*. The C5 run gives the ingredients — extractive F1 0.241/0.175/0.083 vs LLM
0.374/0.380/0.271 — and the honest reading is that **the LLM is better everywhere**, so
0.75 may be too low. **~30 min, blocked on §2.0.**

Live confirmation that this matters: in the containerized end-to-end run, English and
Hindi answers came back **from the extractive fast path even with a working Groq key**,
while Tamil went to the model. If the LLM really is better everywhere, that is quality
being given away on two languages out of three.

### 2.3 🟡 C5 needs a bigger sample

The real-LLM measurement is **20 queries/language, 87% real-model answers**. The
direction is unmistakable (+55% / +117% / +227% token-F1) but:
- 13% of answers are extractive contamination from the rate limit
- the grounding rate still should not be quoted as a hallucination rate at n=20

The citation-validity drop that used to be listed here is **fixed and no longer a reason
to re-run** (§2.5) — but a re-run will now show it, which is worth having.

**Re-run at 200 queries/language with `--pace-s 7`.** ~70 min of wall time and ~400k
tokens. **Blocked on §2.0.**

### 2.4 🟡 C3 — the per-stage `--real-llm` latency run still hasn't happened

`bench/latency.py` has the `--real-llm` flag and it has still **not** been run.

What we now have is better than it was. The generation leg is measured directly, twice,
n=36 each, 0 errors ([GENERATION.md](bench_results/GENERATION.md)):

| run | p50 | p70 | p90 | p95 | p100 |
|---|---|---|---|---|---|
| A | 477 ms | 559 ms | 1401 ms | 1476 ms | 2122 ms |
| B | 495 ms | 525 ms | 646 ms | 692 ms | 702 ms |

**Read those two rows together, not separately.** Identical runs an hour apart moved the
p90 by 2.2×. Any single-run generation percentile in this repo is a snapshot of one
network hour, and the ~450–700 ms voice-to-answer claim should be quoted from the p50s,
which are stable, not from the tails, which are not.

What is still missing is the formal **per-stage** P50/P70/P100 table with a real model in
the loop. **~20 min, blocked on §2.0.**

### 2.5 ✅ Citations — closed, and the fix in this document was wrong

This section used to say: citation validity fell to 0.70 because `gpt-oss-20b` writes
*"according to passage psg:3"* instead of `[psg:3]`, and the fix is a firmer prompt.

**Both halves were wrong.** Measured against the live model:

- The model does not cite in prose. It **truncates the chunk id**. Handed
  `contextual_passage:p0:0` it answers `[p0]` — every call, all three languages, **0/6
  valid citations.**
- The recommended prompt fix was tried first, spelled out as explicitly as it can be
  written (*"copy the id EXACTLY and IN FULL, including every colon and digit, never
  shorten it to [p4]"*). The output was **byte-identical**. A firmer prompt does not
  move this model.

What works is not asking it to do the hard thing: the context is now labelled `[1]`,
`[2]`, and `llm/base.restore_citations` maps the ordinals back to real chunk ids on the
way out, so the grounding check, the citation metric and the UI still see chunk ids.
**0/6 → 7/7, then 1.000 over 28 citations at n=36.**

The same probe caught something nobody was looking for: the English question *"can h
pylori cause vomiting"* was answered **in fluent German**, twice, under a prompt that
said to answer in the question's language. The prompt now names the language outright.
**36/36 correct.**

### 2.6 🟢 Cerebras has never made a live call

`CerebrasGenerator` is implemented, shares the transport with Groq, and is tested
against a stub. `CEREBRAS_API_KEY` is empty, and `https://api.cerebras.ai/v1/models`
returns 403 without one, so nothing about it can be verified from here.

**One specific thing to check first.** `llm/cerebras.py` pins
`default_model = "llama-3.3-70b"`. A pinned Llama id of almost exactly that shape is
what returned *404 does not exist* on Groq. Verify the id resolves before assuming the
provider works. Given what a real key exposed for Groq — a Cloudflare block, two dead
model ids, and a reasoning-token contract nobody knew about — assume at least one
equivalent surprise. It is the second tier of the fallback chain, so this is not urgent,
but do not describe it as "verified".

### 2.7 🟢 STT is verified against a real key but not real human speech

All 30 benchmark clips are gTTS-synthesized. WER en 0.034 · hi 0.245 · hi-en 0.587
(ElevenLabs Scribe). The reference texts and clip ids are in
`bench_results/stt_manifest.jsonl` — record ~5 s each on any phone and re-run
`python -m vrag.bench.stt_eval`. **~10 minutes of human time.**

The **hi-en caveat is now fixed rather than only disclosed** (§2.8). Re-running the
benchmark republishes `STT.md` with a second script-normalized column; until someone
does, that table's hi-en row is stale and says so at the top.

Also: **Sarvam has never made a live call.** A free key at sarvam.ai turns "implemented
fallback" into "verified fallback".

### 2.8 🟢 Smaller known gaps

| Item | Status |
|---|---|
| hi-en WER overstates error | ✅ **Closed.** `bench/translit.py` romanizes Devanagari (with schwa deletion) so a word-perfect code-mixed transcription stops scoring as wrong for using the script the provider was right to use. **0.885 → 0.299** over the 10 clips; two go to exactly 0.000; English unchanged. Both columns are published. Validated on real mixed-script output from Groq `whisper-large-v3` — a *different* provider from the one STT.md reports, recorded in `bench_results/translit_validation.json`. Re-running with an ElevenLabs key is what updates STT.md itself. |
| `StageBudgets.generate_ms = 2500` | ✅ **Closed at 1500**, and the reasoning that used to be here was wrong twice: TTFT is not the generation total, *and* this is not a generation timeout. `call_with_retry` only checks a deadline **before starting an attempt**, so it decides whether a **retry** may start. The hard cap on one call is the provider's `timeout_s` (8 s). Set from the p90 of the worse of the two runs in §2.4. |
| Dockerfile has never been built | ✅ **Built, and it was broken.** `hnswlib` publishes no wheel for this platform, so pip compiled it from source and `python:3.12-slim` has no compiler — *"Unsupported compiler — at least C++11 support is needed!"*. It could never have produced an image. g++ is now installed and purged in one layer. Result: **1.02 GB, boots, healthcheck green ~20 s in, answers in all three languages**, extractive and against a real key. Verified with an **18-document stand-in corpus**, so image mechanics are proven and corpus scale is not. |
| Per-query rows are not kept | 🔴 New. See §2.0 — aggregate-only result files are what made four measurements impossible tonight. |
| Streaming STT (A3) | Never started. Correctly deprioritized — batch STT meets the latency claim. |
| Memory figures are macOS | Not Linux container RSS. The Docker run above is the first Linux boot; RSS at `MAX_DOCS=4000` still has not been measured there. |
| Absolute recall is optimistic | 4,000 of 59,351 docs. Strategy *comparisons* are valid; absolute numbers are not full-corpus. |

---

## PART 3 — Deliberately not done, with reasons

These are closed. Reopening them costs time and returns nothing.

**Deploying to a real container host.** Fly.io and Hugging Face Spaces both hard-fail
with `402 Payment Required` without a card on file, even inside their free tiers. Koyeb
dropped its free compute tier, and at 512 MB could never have run this. All three were
actually attempted; the errors are recorded in
[PERSON_A_HANDOFF.md](PERSON_A_HANDOFF.md). **You decided: no card, anywhere.** The
Cloudflare tunnel serves the full benchmarked 4,000-doc index over real HTTPS. It is the
answer, not a compromise.

The 512 MB point is no longer an estimate: the image that now actually builds is
**1.02 GB**, before a single document is indexed.

**A cross-encoder reranker on the hot path.** 30–80 ms against a 10.4 ms core budget.
Measured, rejected, documented.

**Raising the Tamil threshold.** See §2.1.

**Telling the model harder to cite properly.** See §2.5 — tried, byte-identical output,
rejected in favour of a fix that does not depend on the model cooperating.

---

## PART 4 — If you only do one more technical thing

**Get the corpus back (§2.0), then run this:**

```bash
PYTHONPATH=src .venv/bin/python -m vrag.bench.answer_eval \
  --queries 200 --docs 4000 --real-llm --no-fast-path --pace-s 7 \
  --out bench_results/answers_real_llm.json
```

It closes §2.3 and produces the ingredients for §2.1 step 1 and §2.2 in one run. Watch
for the `provider mix` line at the end — **if it says under 95%, the numbers are not a
model measurement** and the pace needs raising.

If you have a key but no corpus, the useful two minutes is instead:

```bash
GROQ_API_KEY=... PYTHONPATH=src .venv/bin/python -m vrag.bench.generation_eval --n 36
```

---

## Honest summary of project state

**Six requirements, all implemented and measured.** Five are unqualified passes.
Requirement #6 (guardrails) is a qualified pass: adversarial inputs are caught 100% in
all three languages, and abstention on genuine retrieval failure is weak in English,
weak in Hindi, and **non-functional in Tamil** — measured, published, with two rejected
fix attempts documented rather than hidden.

The most valuable thing in this repo is not any single number. It is that the numbers
are true, including the ones that are bad, and that every time something here got
measured instead of assumed, it turned out to be wrong in a way nobody had guessed: a
latency P100 that was our own laptop being busy; a Tamil fix that did not replicate at
full scale; a "real LLM" benchmark that was silently measuring its own fallback; a
citation failure that was blamed on prose and was actually truncation, with the
recommended fix producing byte-identical output; an English question answered in German
under a prompt forbidding exactly that; and a Dockerfile that had been written,
reviewed, and referenced by `fly.toml` without anyone discovering it could not build.

Four of those six were found in the last two hours, in code that already had 440 passing
tests. **The tests were not wrong — they asserted the contract we believed in.** Every
one of these was found by pointing the real thing at the real thing, which is the
argument for §2.0: the remaining unknowns are blocked on a corpus, not on cleverness.
