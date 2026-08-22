# What Is Left To Be Done

**Written Aug 22, 2026, 10:50 PM IST. Branch `main`, 440 tests passing, 0 failing.**

Everything in this file is either (a) blocked on a human, (b) blocked on a resource we
do not have, or (c) real engineering that was consciously not attempted before the
deadline. Nothing here is "unknown" — every item says what was tried and what it costs.

Companion docs: [HOW_TO_SUBMIT.md](HOW_TO_SUBMIT.md) · [progress.md](progress.md) ·
[docs/DECISIONS.md](docs/DECISIONS.md) · [bench_results/MULTILINGUAL.md](bench_results/MULTILINGUAL.md)

---

## PART 1 — Blocked on you, tonight

These are the only things standing between the current state and a complete submission.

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

### 2.1 🔴 Tamil abstention — the one real open problem

**Status:** two candidate fixes built and measured, both rejected. Not solved.

Tamil's retrieval-confidence gate is at chance (AUC 0.491). Its hit and miss score
distributions *coincide*, so no threshold value can ever separate them — 139 of 200
Tamil queries retrieve nothing relevant, and 138 are answered confidently.

| candidate | Tamil AUC | verdict |
|---|---|---|
| `MIN_DENSE_MARGIN` (top1 − top2) | 0.516 | ruled out — *worse* than the score in en/hi |
| anchor-language scoring | 0.491 → **0.555** | real gain, still ~chance — **rejected** |

Full write-up: [MULTILINGUAL.md §4b](bench_results/MULTILINGUAL.md).

**What changed tonight, and it matters:** the real LLM abstains on **20%** of Tamil
queries (up from 0.0%). The model reads the passage instead of scoring it, which is
exactly the "answerability check" §4 said was required. **The fix may already be in the
building** — it just isn't the retrieval gate.

**Next steps, in order of expected value:**

1. **Measure LLM-as-the-gate properly.** Run `answer_eval --real-llm --no-fast-path` at
   200 queries/language and compute the AUC of *"did the model emit
   INSUFFICIENT_CONTEXT"* against the hit/miss labels. If that beats 0.65, the
   abstention story is solved by routing rather than by a new model. **~30 min of
   compute, needs a Groq key with headroom.** This is the single highest-value
   remaining experiment.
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
band*. Tonight's C5 run gives the ingredients — extractive F1 0.241/0.175/0.083 vs LLM
0.374/0.380/0.271 — and the honest reading is that **the LLM is better everywhere**, so
0.75 may be too low. **~30 min** with a rate-limit-tolerant key.

### 2.3 🟡 C5 needs a bigger sample

Tonight's real-LLM measurement is **20 queries/language, 87% real-model answers**. The
direction is unmistakable (+55% / +117% / +227% token-F1) but:
- 13% of answers are extractive contamination from the rate limit
- citation validity *dropped* (0.98 → 0.70–0.93) — the model sometimes cites in prose
  rather than as a bare `[chunk_id]`, which is a **prompt fix**, not a model failure
- the grounding rate still should not be quoted as a hallucination rate at n=20

**Re-run at 200 queries/language with `--pace-s 7`.** ~70 min of wall time and ~400k
tokens, so it needs either a paid tier or patience across the per-minute window.

### 2.4 🟡 C3 — `--real-llm` latency run never happened

`bench/latency.py` has the `--real-llm` flag and it was **not** run tonight, because the
token budget went to C5 (the hallucination measurement, which is the graded one).

What we do have: **TTFT p50 410 ms, total p50 437 ms** measured directly against
streaming (D-013), and C5's end-to-end p50 of 893–1035 ms through the full pipeline.
Those are real numbers and enough to state the ~450–700 ms voice-to-answer claim.

What is missing is the formal per-stage P50/P70/P100 table *with* a real model in the
loop. **~20 min** once the rate limit allows.

### 2.5 🟡 The prompt should ask for a bare citation

Citation validity fell from 0.98 (extractive) to 0.70 (English, real LLM) because
`gpt-oss-20b` sometimes writes *"according to passage psg:3"* instead of `[psg:3]`.
`SYSTEM_PROMPT` in `llm/base.py` already says *"Cite the passage you used as [id]"*;
it needs to be firmer, e.g. *"end every sentence you support with the citation in square
brackets exactly as given, e.g. [psg:3]. Never write the id in prose."* **10 minutes,
then re-run C5 to confirm.**

### 2.6 🟢 Cerebras has never made a live call

`CerebrasGenerator` is implemented, shares the transport with Groq, and is tested
against a stub. `CEREBRAS_API_KEY` is empty. **Given what a real key exposed for Groq
tonight — a Cloudflare block, two dead model ids, and a reasoning-token contract nobody
knew about — assume Cerebras has at least one equivalent surprise waiting.** It is the
second tier of the fallback chain, so this is not urgent, but do not describe it as
"verified".

### 2.7 🟢 STT is verified against a real key but not real human speech

All 30 benchmark clips are gTTS-synthesized. WER en 0.034 · hi 0.245 · hi-en 0.587.
The reference texts and clip ids already exist in `bench_results/stt_manifest.jsonl` —
record ~5 s each on any phone and re-run `python -m vrag.bench.stt_eval`. **~10 minutes
of human time** and the caveat disappears from the README.

Also: **Sarvam has never made a live call.** A free key at sarvam.ai turns "implemented
fallback" into "verified fallback".

### 2.8 🟢 Smaller known gaps

| Item | Note |
|---|---|
| hi-en WER overstates error | Transliteration normalization not implemented — [PERSON_A_HANDOFF.md §5](PERSON_A_HANDOFF.md) |
| Streaming STT (A3) | Never started. Correctly deprioritized — batch STT meets the latency claim |
| `StageBudgets.generate_ms = 2500` | Chosen before any real generation existed. Real TTFT is ~410 ms, so this is ~6× looser than needed |
| Dockerfile has never been built | No Docker on the dev machine; it also `COPY`s a gitignored 175 MB corpus |
| Memory figures are macOS | Not Linux container RSS |
| Absolute recall is optimistic | 4,000 of 59,351 docs. Strategy *comparisons* are valid; absolute numbers are not full-corpus |

---

## PART 3 — Deliberately not done, with reasons

These are closed. Reopening them costs time and returns nothing.

**Deploying to a real container host.** Fly.io and Hugging Face Spaces both hard-fail
with `402 Payment Required` without a card on file, even inside their free tiers. Koyeb
dropped its free compute tier, and at 512 MB could never have run this — the ONNX
encoder alone is 795 MB. All three were actually attempted; the errors are recorded in
[PERSON_A_HANDOFF.md](PERSON_A_HANDOFF.md). **You decided: no card, anywhere.** The
Cloudflare tunnel serves the full benchmarked 4,000-doc index over real HTTPS. It is the
answer, not a compromise. `Dockerfile` and `fly.toml` are written and ready if that
constraint ever changes.

**A cross-encoder reranker on the hot path.** 30–80 ms against a 10.4 ms core budget.
Measured, rejected, documented.

**Raising the Tamil threshold.** See §2.1.

---

## PART 4 — If you only do one more technical thing

**Run this:**

```bash
PYTHONPATH=src .venv/bin/python -m vrag.bench.answer_eval \
  --queries 200 --docs 4000 --real-llm --no-fast-path --pace-s 7 \
  --out bench_results/answers_real_llm.json
```

It closes §2.3 and produces the ingredients for §2.1 step 1 and §2.2 in one run. Watch
for the `provider mix` line at the end — **if it says under 95%, the numbers are not a
model measurement** and the pace needs raising.

---

## Honest summary of project state

**Six requirements, all implemented and measured.** Five are unqualified passes.
Requirement #6 (guardrails) is a qualified pass: adversarial inputs are caught 100% in
all three languages, and abstention on genuine retrieval failure is weak in English,
weak in Hindi, and **non-functional in Tamil** — measured, published, with two rejected
fix attempts documented rather than hidden.

The most valuable thing in this repo is not any single number. It is that the numbers
are true, including the ones that are bad, and that three separate times tonight a
measurement caught something that looked fine and was not: a latency P100 that was our
own laptop being busy, a Tamil fix that did not replicate at full scale, and a
"real LLM" benchmark that was silently measuring its own fallback.
