# Decision Log

Every non-obvious technical choice, why it was made, and what evidence backs it.
Reverse chronological. **If a decision was later overturned by measurement, that is
recorded here rather than quietly edited away.**

---

## D-014 · A benchmark that silently measures its own fallback
**Date:** Aug 22 · **Status:** fixed

The first `--real-llm` run printed a clean table under the header
`provider=groq:openai/gpt-oss-20b`. **Six of 90 answers came from Groq.** The other 84
were produced by the terminal extractive tier after the provider hit its rate limit, and
nothing in the output said so — the numbers were extractive numbers wearing the model's
name.

Two things hid it:

- **`path` does not mean what it looks like.** It records whether the extractive *fast
  path* was taken, so everything else is `"full"` — including a request that tried the
  LLM, failed, and was served by the fallback. Tamil reported `{'full': 60}` while using
  the model zero times.
- **The fallback chain is designed to hide failures.** That is correct for a live
  service and exactly wrong for a measurement. Resilience and instrumentation want
  opposite things here, and nothing had reconciled them.

The tell was in plain sight and nearly missed: **p50 latency of 12.79 ms for Tamil.** A
real Groq call is ~450 ms. A "real LLM" benchmark reporting single-digit-millisecond
latency is arithmetically impossible, and it printed without comment.

`bench/answer_eval` now reads the provider the harness actually recorded per request,
counts `degraded` reasons, and **prints a loud warning when under 95% of answers came
from the real model**. It also gained `--pace-s`, because the binding constraint is
Groq's **8,000 tokens per minute**, not its request count: the shipped pipeline sends
five retrieved chunks, so one call costs **671 tokens** — about 12 calls per minute, not
the ~20 a naive request-based estimate suggests.

**The general point, which is the reason this is a decision and not a bugfix:** every
number in this repo produced through the harness inherits the harness's fallback
behaviour. A benchmark must report *which component answered*, or it is measuring
whatever happened to survive.

---

## D-013 · First contact with a real model broke three things
**Date:** Aug 22 · **Status:** fixed · **Closes C1, C2**

`GROQ_API_KEY` arrived. The provider chain did not work — not "worked worse than
expected", did not work at all — and **every one of these passed against the stubbed
transport**, because the tests asserted the wire shape we believed in. D-008 flagged the
risk ("written from the documented wire format; no key has ever been used"); this is
what it cost.

**1. No `User-Agent` → Cloudflare 403.** urllib sends `Python-urllib/3.12`. Groq sits
behind Cloudflare, which rejects that signature with `error code: 1010` before the
request reaches the API. Not auth, not Groq, not the model. Any UA fixes it.

**2. The pinned models no longer exist.** `llama-3.3-70b-versatile` and
`llama-3.1-8b-instant` both 404 with *"does not exist or you do not have access to it"*.
Both Llama families are gone from the account's catalogue. The open question this repo
carried for days — *70b for quality vs 8b for TTFT, measure before choosing* — was moot;
neither candidate existed. **A pinned model id is a dependency with no lockfile.**

Re-measured across everything the account can actually see:

| model | answer | cites | exact `INSUFFICIENT_CONTEXT` |
|---|---|---|---|
| **`openai/gpt-oss-20b`** | **548 ms** | yes | **yes** — shipped |
| `openai/gpt-oss-120b` | 2335 ms | yes | yes |
| `groq/compound-mini` | 1694 ms | yes | yes |
| `qwen/qwen3.6-27b` | 442 ms | yes | **no** — leaks `<think>` traces into content |

The quality/latency tradeoff the old comment described is gone: the 120b is 4× slower
for a byte-identical answer on this task. Qwen is disqualified on contract, not speed —
it never emits the exact string `orchestrator.py` depends on.

**3. The replacement models are reasoning models — a different contract.** gpt-oss spends
completion tokens on a hidden `reasoning` channel before emitting any `content`, and
`max_tokens` caps both together. At default effort, reasoning consumed **89–133 of a
160-token budget**.

That failed **asymmetrically by language**, which is what made it dangerous. Devanagari
and Tamil tokenize far less efficiently than Latin script, so English still squeezed out
an answer while **Hindi and Tamil returned empty content** — and `orchestrator.answer()`
treats an empty generation as the model declining. **Every Hindi and Tamil question would
have been silently refused by a system that looked healthy in English.** On a submission
whose entire premise is three languages, tested in English, that ships.

`reasoning_effort="low"` cuts reasoning to 11–13 tokens, answers all three languages with
citations, and is *faster* (370–514 ms vs 500–640 ms). It also fixed a quality bug: at
default effort the Hindi answer said *निग्रह* for *निगम*.

**4. Citations come back full-width in Hindi.** The model cited `【psg:1】`, not `[psg:1]`.
The ASCII-only citation regex left that marker in the answer, so `psg` counted as an
unsupported content word against the grounding threshold and the citation was invisible
to `answer_eval`'s validity check — **again visible only in Hindi**, reading as "the
guardrail is worse in Hindi" rather than as a bracket-matching bug.

**C1 verified live:** answers en/hi/ta in the question's own language, with citations,
and emits exact `INSUFFICIENT_CONTEXT` on unanswerable context.
**C2 verified live:** real provider streaming, **TTFT p50 410 ms vs 437 ms total**.

---

## D-012 · Anchor-language abstention scoring: built, measured, **rejected**
**Date:** Aug 22 · **Status:** implemented, default OFF, on evidence

`MULTILINGUAL.md` §4 proved the Tamil abstention gate reads a signal that carries no
relevance information (AUC 0.491) and diagnosed why: a Tamil query is compared against
an *aligned Tamil* passage, so it is a same-language comparison scoring high on surface
similarity regardless of relevance.

That diagnosis implies its own fix. The corpus is English-anchored; the Indic renderings
exist so retrieval can **find** things, and nothing forces the *confidence* judgment to
use them. So: a second HNSW index over English chunks only, scored per query.

**Measured at 4,000 docs / 200 queries — Tamil AUC 0.491 → 0.555.** Real, reproducible,
and rejected. On this repo's own scale 0.555 is one step above "arbitrary", and the
sweep shows what it means: at a 0.45 threshold it refuses **43.3%** of answerable Tamil
questions to catch **42.9%** of unanswerable ones. That is the diagonal — the
performance of refusing at random. Best variant tried (`z_en`) reached 0.595.

**The reason this entry exists is the methodology, not the feature.** The same
experiment at 1,500 docs / 78 queries measured **0.669** — comfortably shippable-looking.
It did not replicate. A 78-query sample carries a standard error near ±0.07 on an AUC in
this range, i.e. the size of the whole claimed effect. Shipping on it would have given
Tamil a random refusal policy **and made the guardrail table look better**, which is the
same class of self-deception §4 was written to catch.

Two controls were run before accepting the negative:
- an exhaustive dense product gives the identical 0.553, so it is not HNSW approximation;
- scoring Tamil against Tamil-only chunks gives 0.488, chance — the mechanism in §4 is
  confirmed, it just does not yield enough signal to act on.

**Kept anyway**, at `USE_ANCHOR_SCORE = False`: it costs one k=1 probe over a third of
the corpus with no extra encoding, `gate_eval` now reports the column permanently, and
it is the scaffolding an answerability cross-encoder plugs into. Keeping a measured
negative is cheaper than having the next person rediscover it.

**One behaviour change did survive.** The extractive fast path is disabled for Tamil.
Tamil cosines are the highest of any language while its gate sits at chance, so a
cosine-thresholded fast path fires on 73% of Tamil queries of which 70% retrieved
nothing relevant — discarding the only component left that can read the passage and
answer `INSUFFICIENT_CONTEXT`. English and Hindi keep it; their signals work.

---

## D-011 · The harness could still raise; now it cannot
**Date:** Aug 22 · **Status:** fixed

`harness/orchestrator.py` opens with "no path can raise: every failure maps to a
typed refusal". That was not true. `first_working` raises `RuntimeError` when every
provider fails, and nothing between it and the FastAPI handler caught it — so a
total provider outage returned a 500 instead of a refusal.

The terminal extractive tier made this unlikely, not impossible: `_generate` appends
that tier only when no generator is *already* named `extractive`, so any caller
supplying its own failing generator under that name removes the safety net entirely.
Now wrapped, mapped to `UNGROUNDED_GENERATION`, and marked `generate_failed:*` in
`degraded`. Regression test:
`TestResilience::test_total_provider_failure_refuses_instead_of_raising`.

**Worth stating plainly:** the docstring described the contract correctly and the
code did not implement it. Documented behaviour that has no test is a claim, not a
guarantee.

---

## D-010 · The extractive fast path was routing on RRF, not similarity
**Date:** Aug 22 · **Status:** fixed · **Supersedes part of D-004**

`PipelineConfig.fast_path_score = 0.032` was compared against `result.top_score` —
the **fused RRF score**. This is precisely the bug recorded as #4 in progress.md
(the retrieval gate thresholding RRF), surviving in a second place because it was
never re-checked after the gate was fixed.

RRF sums `1/(60+rank)`, so a hit ranked first by both retrievers scores
`2/61 = 0.0328`, and one ranked first by dense alone scores `0.0164`. A threshold of
0.032 therefore selected for **rank agreement between dense and BM25**, not for
similarity to the question:

| situation | RRF | routed to |
|---|---|---|
| dense rank 1, BM25 rank 1 | 0.0328 | extractive (skips LLM) |
| dense rank 1, BM25 rank 4 | 0.0320 | extractive |
| dense rank 1, BM25 rank 5 | 0.0318 | LLM |
| dense rank 1, BM25 absent | 0.0164 | LLM |

So a passage retrieved at cosine 0.95 that BM25 happened to disagree about went to
the LLM, while one both retrievers weakly agreed on at cosine 0.55 skipped it.
Inverted, and invisible: with no `GROQ_API_KEY` both branches are local, so nothing
in the observable behaviour or the latency numbers exposed it.

**Why it mattered enough to fix on deadline day:** the moment a Groq key is added —
the first item on the remaining-work list — this decides whether the real model is
called at all.

Now reads `top_dense_score` (cosine) with a default of **0.75**, above the 0.775
median cosine of a successful English retrieval and well clear of the 0.716 miss
median (`bench_results/gate_discrimination.json`). Three regression tests pin the
routing to the cosine scale.

**Explicitly not calibrated.** Choosing this value properly requires comparing
extractive against real LLM answers per score band, which needs a key. 0.75 is
principled, not measured, and is labelled as such in the code.

---

## D-009 · Tool-calling loop: built, but OFF by default
**Date:** Aug 21 · **Status:** decided

The brief names "tool calls" under requirement #5 and nothing implemented them.
(`PERSON_C.md` claimed `plan.md` described `search_corpus` / `refine_query` /
`no_answer`; it does not — grep finds no mention. The claim was wrong about our own
docs.) `harness/tools.py` now provides them with typed calls, JSON schemas, a hop cap
and a deadline.

**It is disabled by default,** which is the actual decision. Each hop costs another
retrieval — and a model-driven hop another round trip — against a 200ms core budget.
It is only worth spending where retrieval landed in the doubtful band: above the
abstention threshold, below confident (`tool_loop_weak_below = 0.62`). Everywhere else
it buys nothing and costs latency.

**Two drivers, only one verified.** A deterministic local policy picks the tool from
retrieval scores — fully offline and tested. The model-driven path (a generator
exposing `supports_tools`) is wired but has never run, because no key exists. The tools
are identical either way, so this is real tool calling whose *policy* is local, not a
mock of it.

---

## D-008 · Cerebras implemented as the real second tier
**Date:** Aug 21 · **Status:** decided, unverified against the live API

`plan.md`, this file and `harness/resilience.py` all described the chain as
"Groq → Cerebras → local extractive". **Only Groq existed.** The chain was really
"Groq → extractive", so a Groq outage silently downgraded every answer to sentence
extraction — a documented feature that was not real.

Both providers are OpenAI-compatible, so the transport, SSE parsing and TTFT
accounting moved into `llm/openai_compat.py` and each provider is now a four-line
subclass. Two independent network tiers is the entire point of a fallback chain.

**Unverified:** written from the documented wire format; no Cerebras key has been
used. Tests exercise the shape against a stubbed transport, not the live API.

---

## D-007 · STT provider: ElevenLabs Scribe v2 Realtime (default), Sarvam implemented as alternate
**Date:** Aug 18 · **Status:** decided, pending live confirmation

**Criterion given:** whichever produces output *faster*.

**Original reasoning (WRONG — overturned):** the first plan argued Sarvam wins because
it is India-hosted, saving 100–200ms RTT versus US-hosted ElevenLabs, and called this
the deciding factor.

**Measurement that overturned it** (`scripts/measure_rtt.py`, this machine, Aug 18):

| Host | TCP connect (median of 7) | TCP+TLS |
|---|---|---|
| api.sarvam.ai | 53.0 ms | 177.8 ms |
| api.elevenlabs.io | 52.2 ms | 165.1 ms |
| api.groq.com | 55.2 ms | 119.4 ms |
| google.com (reference) | 51.4 ms | 116.5 ms |

Both providers terminate at edge PoPs with effectively identical proximity. The
geography advantage does not exist. ElevenLabs was in fact marginally faster on
full TLS.

**Decision:** default to **ElevenLabs Scribe v2 Realtime**.
- Network: a wash (measured above)
- Published latency: ElevenLabs ~150ms p50 / 250ms p95 / 400ms p99; Sarvam publishes no figures
- Independent benchmarks rate Scribe v2 the fastest major commercial STT API in 2026

**What Sarvam is still better at:** Indic accuracy and code-mixed Hinglish. That is a
real advantage, but accuracy was not the axis being optimized here.

**Risk / caveat:** a TLS handshake is not a streaming-inference measurement. It refutes
the geography claim but does not by itself prove end-to-end STT is faster. Therefore
both providers are implemented behind `STTProvider`, and `bench/stt` measures them
head-to-head on identical audio. Switching is one env var (`STT_PROVIDER`).

**Addendum, johniton branch, Aug 18:** found and fixed a real bug while hardening the
providers for A1 — `sarvam.py` called the `/speech-to-text` (transcribe) endpoint with
a `saaras` model name, but `saaras` is Sarvam's *translate*-to-English model family;
`/speech-to-text` needs `saarika`. Switched the default to `saarika:v2.3` and made both
providers' model names overridable via env (`ELEVENLABS_STT_MODEL` / `SARVAM_STT_MODEL`)
without a redeploy. `src/vrag/bench/stt_eval.py` (the head-to-head harness this decision
calls for) now exists and is offline-tested, but **has not been run against real audio or
a real key** — no microphone or API key was available in that session. The decision to
default to ElevenLabs therefore still rests on the network-RTT-parity + published-latency
argument above, not on a real WER/latency comparison. That comparison is still the
open item that would actually settle this.

**Addendum 2, johniton branch, Aug 19 — first real ElevenLabs key:** the user created an
ElevenLabs API key (Speech-to-Text scope only) and this session made the first real calls
against the live API. Sandbox has no microphone, so test clips were generated via TTS
(gTTS) rather than recorded - real speech content, synthetic delivery.

- Clear English ("What is a corporation?") and clear Hindi
  ("भारत की राजधानी क्या है") both transcribed correctly, confidence ~0.999,
  ~1-1.5s latency per call. **The request contract is confirmed correct**: auth header,
  multipart field names, JSON response shape all work as coded, no fixes needed there.
- A truncated clip (cut mid-word) returned only the audible words with confidence still
  ~0.998 - Scribe silently drops the inaudible tail rather than flagging uncertainty, so
  the confidence signal reflects "how sure am I about what I transcribed," not "how much
  of the audio was unclear." Worth knowing; not fixable by adjusting the mapping.
- A heavily noise-degraded clip surfaced a **real bug**: it came back as
  `text="[static]"` with a `words` entry of `type="audio_event"` (not `type="word"`) and
  logprob -0.13 - Scribe is highly confident it heard static. The confidence heuristic
  averaged every word's logprob regardless of type, so this would have passed
  `MIN_TRANSCRIPT_CONFIDENCE` as a fake-genuine transcript and reached retrieval. Fixed
  in `src/vrag/stt/elevenlabs.py` to only count `type="word"` entries; if the API
  returns a words breakdown with none of it being real speech, confidence is forced to
  0.0. Re-verified live through the actual `run_input_gate()` call, not just in
  isolation: the noisy clip now correctly returns `RefusalReason.TRANSCRIPT_UNCLEAR`.

Still not settled: this is one account's Speech-to-Text scope, tested with 4 synthetic
clips, not the 30-clip real-human-audio WER benchmark `bench/stt_eval.py` calls for, and
Sarvam remains completely unverified (no key created for it - the task only requires
picking one provider, and ElevenLabs is it).

**Addendum 3, johniton branch, Aug 20 — the 30-clip benchmark actually ran:** `bench/stt_eval.py`
was executed for the first time, against the live ElevenLabs key, with 30 gTTS-synthesized
clips (still not real human speech - no mic in this sandbox, documented as a limitation in
the report itself). Running it immediately found a bug in the benchmark's own scoring, not
the provider: `word_error_rate()` did no case/punctuation normalization, so perfect
transcriptions like "What is Hightail software?" scored as fully wrong against a lowercased,
unpunctuated reference. Fixed using the same Devanagari-safe keep-set approach as
`index/lexical.py`'s tokenizer (plain `\w` excludes combining marks), carving the two
Devanagari punctuation codepoints back out since those need stripping. Real results after
the fix: English WER 0.034, Hindi 0.245, hi-en (code-mixed) 0.587 at ~1.1-1.4s p50 latency.
The hi-en number is misleading taken alone - Scribe correctly returns native mixed-script
output (Devanagari for Hindi words, Latin for English) against a reference that was
hand-authored in pure romanized Latin script, so raw string WER penalizes a correct
transcription for using the "wrong" script. Full writeup in `bench_results/STT.md`.

Separately: two real attempts to put this behind a public URL (Fly.io, then Hugging Face
Spaces' Docker SDK) both hit a payment requirement on the free tier, not a technical
blocker - see `PERSON_A.md` A5. This decision (ElevenLabs as STT provider) is unaffected;
deployment is a separate, still-open problem.

---

## D-006 · Corpus: Hindi validation parquet only (461.9 MB), not the 55.6 GB dataset
**Date:** Aug 18 · **Status:** decided

The HF repo exposes per-language parquet files (`validation/hinval.parquet` etc.),
so we never touch the full 55.6 GB. Hindi validation alone is 461.9 MB and carries
aligned English for every row — a bilingual corpus for the price of one file.
Marathi (473.6 MB) and Tamil (493.0 MB) are drop-in additions if time allows.

---

## D-005 · RRF over a cross-encoder reranker
**Date:** Aug 18 · **Status:** decided

A cross-encoder costs 30–80ms — a third of the entire core-RAG budget. RRF is O(k),
runs in microseconds, needs no model, and fuses two retrievers that fail in
uncorrelated ways. It also consumes *ranks*, so BM25 scores and cosine similarities
never need to be made commensurable.

---

## D-004 · In-process HNSW, not a hosted vector DB
**Date:** Aug 18 · **Status:** decided · **Measured:** 0.22ms query on 1k vectors

A network hop to Pinecone/Qdrant Cloud costs 20–100ms for no benefit at our corpus
size. hnswlib in the app's own address space answers in 1–3ms. HNSW *is* the vector
database, in the same sense SQLite is a database.

---

## D-003 · Embedding model: `paraphrase-multilingual-MiniLM-L12-v2`
**Date:** Aug 18 · **Status:** decided · **Supersedes:** plan's original `multilingual-e5-small`

`intfloat/multilingual-e5-small` is **not available in fastembed 0.8.0** (verified
against `TextEmbedding.list_supported_models()`). Benchmarked the alternative:

| Measurement | Result |
|---|---|
| EN query ↔ HI query (same meaning) | **0.988** |
| HI query ↔ EN answer passage | **0.653** |
| EN query ↔ unrelated content | **0.103** |
| Warm single-query encode | **~8 ms** |

Cross-lingual separation is clean and latency fits the budget. `multilingual-e5-large`
was rejected: 1024d and 2.24 GB, far too slow for a 200ms target.

---

## D-002 · Local ONNX embeddings, never a hosted embedding API
**Date:** Aug 18 · **Status:** decided

A hosted embedding call costs 80–150ms and would exhaust the core-RAG budget before
retrieval even starts. This is a hard architectural constraint, not an optimization.

---

## D-001 · The 200ms target is met on an explicitly-scoped clock
**Date:** Aug 17 · **Status:** decided

Literal mic-to-answer under 200ms is not physically achievable: STT alone is ~150ms
p50 and the fastest LLM TTFT is ~100–150ms. We therefore define three clocks, hit
<200ms on the core RAG window (transcript → first token), and publish the full-chain
number beside it rather than hiding it. See `docs/LATENCY.md`.
