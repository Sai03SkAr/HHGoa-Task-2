# Progress Tracker

**Last updated:** Aug 22, 2026 · branch **`main`** — every branch is now merged into it
**Test status: 434 passing, 0 failing**, fully offline

All five branches (`sai`, `sai-person-c`, `johniton`, `harsh`, `origin/sai`) were
ancestors of `harsh`, so `main` fast-forwarded to it with no conflicts and nothing
stranded. **`main` is the submission branch; the others are history.**

Read this file first if you are picking up the project. It records what is done,
what is proven by measurement, what is broken, and what is left.

Companion docs: [CONTEXT.md](CONTEXT.md) (pick it up cold) · [plan.md](plan.md) (what & why) · [docs/DECISIONS.md](docs/DECISIONS.md) (decision log)

---

## 0. Quick start

```bash
uv venv --python 3.12 .venv
uv pip install pydantic pytest fastapi uvicorn httpx numpy hnswlib fastembed datasets python-multipart
PYTHONPATH=src .venv/bin/python -m pytest tests/     # 484 tests, offline, ~1s
```

Build the corpus (the parquet symlinks are machine-specific and untracked):
```bash
python scripts/fetch_corpus_data.py hi ta
PYTHONPATH=src .venv/bin/python -m vrag.data.ingest --max-queries 6000 --extra-langs ta
```

Run locally:
```bash
MAX_DOCS=4000 PYTHONPATH=src .venv/bin/python -m uvicorn vrag.api.server:app --port 8000
```

Run on a **public HTTPS URL** (needs `brew install cloudflared`, no account, no card):
```bash
./scripts/serve_public.sh
```

> **`.env` is now actually loaded.** It was not, until Aug 21 — see §4 bug 1. If you
> put keys in `.env`, they take effect; real environment variables still win over it.

---

## 1. Status by requirement

| # | Requirement | Status | Evidence |
|---|---|---|---|
| 1 | Speech-to-text | 🟢 **ElevenLabs live-verified** | Real key, real API calls: English + Hindi transcribed correctly, request contract confirmed, a real confidence-leak bug found and fixed (non-speech audio was passing the low-confidence gate as a fake transcript). 30-clip WER benchmark run: **en 0.034 · hi 0.245 · hi-en 0.587** — [bench_results/STT.md](bench_results/STT.md) explains why hi-en overstates real error. **Open:** clips are gTTS-synthesized, not human speech; Sarvam is implemented but has never made a live call. |
| 2 | Chunking (vast) | 🟢 **done** | 9 strategies, 12 configs, scored against real `is_selected` labels — [RETRIEVAL.md](bench_results/RETRIEVAL.md) · [MULTILINGUAL.md](bench_results/MULTILINGUAL.md) |
| 3 | < 200ms | 🟢 **PASS on the core clock** | core RAG P50 **10.4 ms** / P70 11.6 / P90 13.7 (re-measured Aug 22; the old P100 172.6 was CPU contention, see [LATENCY.md](bench_results/LATENCY.md)). Scope is stated explicitly, never as a bare number — [docs/LATENCY.md](docs/LATENCY.md). **Real-LLM number still unmeasured** (no key). |
| 4 | P50/P70/P100 | 🟢 **done** | per-stage, cold+warm, 200 queries; live `/latency` from persisted traces |
| 5 | Harness | 🟢 **done** | typed stages, retry, circuit breaker, real Groq→Cerebras→extractive chain, tool loop, SSE streaming, JSONL trace persistence |
| 6 | Guardrails | 🟡 **strong on adversarial, weak on retrieval failure** | injection/unsafe/out-of-corpus/nonsense **100% in en+hi+ta**. But abstention on *genuine retrieval failure* is weak (en AUC 0.601, hi 0.679) and **non-functional in Tamil (0.491, below chance)**. A fix was implemented and measured on Aug 22 — anchor-language scoring, Tamil 0.491→0.555 — and **rejected as insufficient**: [MULTILINGUAL.md §4b](bench_results/MULTILINGUAL.md). See §5. |

Legend: 🟢 done · 🟡 partial/qualified · 🔴 not started

---

## 2. Merge verification (Aug 21)

`sai` = Person B's work + `origin/johniton` (A) + `sai-person-c` (C). Verified by
running the merged system, not only the suite:

| Check | Result |
|---|---|
| Full test suite | ✅ 434 passing, 0 failing |
| Server boot, 3-language index | ✅ `{"ready":true,"languages":["en","hi","ta"]}` |
| `/ask` English · Hindi · Tamil | ✅ all answer; Tamil retrieves a weak passage (expected, R@5 0.299) |
| Guardrails: injection ×3 langs | ✅ all refused, `reason=injection` |
| Guardrails: unsafe, empty | ✅ refused |
| Guardrails: out-of-scope intent | ✅ refused (`book me a flight`, `what is my bank balance`) |
| Guardrails: gibberish latin + **Devanagari + Tamil** | ✅ all refused — B6's Indic fix works live |
| `/ask/stream` SSE | ✅ `meta` → `token`* → `done` |
| `/latency`, `/stats` | ✅ percentiles + per-stage; traces survive restart |
| `/` web UI | ✅ 200, 11.7 KB |

**The merge is functionally sound.** Three real defects were found by doing this —
all fixed, see §4.

### Re-verified live on merged `main` (Aug 22, 19:00 IST)

Full 4,000-doc index, real server, real HTTP — not the test suite:

| Check | Result |
|---|---|
| Startup | ✅ `{"ready":true,"docs":4000,"chunks":12000,"build_s":207.5,"languages":["en","hi","ta"]}` |
| `/health` provider honesty | ✅ `llm:"extractive"`, `stt:"elevenlabs"` — reports what actually resolved |
| `/ask` en · hi · ta, in-corpus | ✅ all three answer with 5 citations, core 12–18 ms |
| Out-of-corpus question (hi) | ✅ correctly refused — *not* a regression, the answer genuinely is not in a 4,000-passage slice |
| Injection × 3 languages | ✅ all `reason=injection` |
| Unsafe · empty · out-of-scope intent | ✅ all refused, each with its own reason |
| Gibberish latin + Devanagari + Tamil | ✅ all `reason=gibberish` |
| **Tamil routing** | ✅ `path=full` — the new fast-path exclusion fires live; English/Hindi still take `extractive` |
| `/ask/stream` SSE | ✅ `meta` → `token`* → `done` |
| `/latency`, `/stats` | ✅ percentiles + per-stage, persisted traces survive restart |
| `/` web UI | ✅ 200, 12.5 KB, insecure-origin mic check present |

One user-visible gap surfaced only by doing this: `GIBBERISH` and `OUT_OF_SCOPE_INTENT`
had no refusal message and fell through to a generic *"I can't answer that."* — two of
the four categories a judge is most likely to try. Fixed, with a test asserting every
`RefusalReason` has its own distinct message.

### Second review pass (Aug 22, on merged `main`)

Re-reading the combined tree end to end — rather than only running its tests — found
three more, bugs 13–15 in §4. The one worth singling out is **#13**: the extractive
fast path was thresholding the RRF score, which is the *same* defect as bug #4 in a
second location, still there because nothing re-checked the other call site after #4
was fixed. It is invisible today (with no key, both branches are local) and becomes
decisive the moment `GROQ_API_KEY` is set, since it decides whether the real model is
called at all. **A fixed bug is not a fixed class of bug** — that is the lesson worth
carrying out of this project.

---

## 3. Measured results

### Retrieval — three languages, 4,000 docs, 200 labelled queries
Full tables: [RETRIEVAL.md](bench_results/RETRIEVAL.md) · [MULTILINGUAL.md](bench_results/MULTILINGUAL.md)

| strategy | en R@5 | hi R@5 | ta R@5 |
|---|---|---|---|
| **crosslingual_passage** *(shipped)* | 0.803 | **0.625** | **0.299** |
| contextual_passage | **0.831** | 0.487 | 0.050 |
| passage_native *(baseline)* | 0.806 | 0.477 | 0.040 |
| fixed_256_64 *(naive control)* | 0.811 | — | — |

**Cross-lingual indexing gain: Hindi +31%, Tamil +648% (7.5×).** Its value grows with
linguistic distance from English. Retrieval latency stays flat at ~10–13 ms p50.

### Guardrails — after the Indic gibberish fix
| lang | F1 | abstention recall | false-abstain | nonsense |
|---|---|---|---|---|
| en | 0.969 | 1.000 | 5.0% | 7/7 |
| hi | 0.959 | 1.000 | 6.7% | 7/7 |
| ta | 1.000 | 1.000 | 0.0% | 7/7 |

> ⚠️ **Read this table with [MULTILINGUAL.md §4](bench_results/MULTILINGUAL.md).** It
> scores *adversarial* inputs, which are easy. On *retrieval failure* the gate is weak
> in English and Hindi and inert in Tamil. Tamil's 1.000 is the most misleading number
> in this repo. See §5.

### Answer quality (extractive path — no LLM has run)
| lang | token F1 | exact match | citation validity |
|---|---|---|---|
| en | 0.241 | 0.016 | 0.989 |
| hi | 0.175 | 0.000 | 0.980 |
| ta | 0.083 | 0.000 | 0.980 |

> Re-measured Aug 22 after the keyless generator tier changed from `MockGenerator`
> (first sentence of the top chunk) to the real `ExtractiveGenerator` (best
> query-overlap sentence). Hindi +14% and Tamil +80%; English essentially flat.

### Answer quality with a REAL model (C5, Aug 22 — no longer blocked)

`--real-llm --no-fast-path --pace-s 7`, 20 queries/language, `openai/gpt-oss-20b`.
**87% of answers came from the real model** (52/60); the remaining 13% fell back to
extractive on the token-per-minute cap and the run says so out loud — see D-014.

| lang | extractive F1 | **real LLM F1** | change | cite ok | **abstain** | p50 |
|---|---|---|---|---|---|---|
| en | 0.241 | **0.374** | **+55%** | 0.696 | 0.050 | 893 ms |
| hi | 0.175 | **0.380** | **+117%** | 0.765 | 0.250 | 921 ms |
| ta | 0.083 | **0.271** | **+227%** | 0.933 | **0.200** | 1035 ms |

**The most important number in this table is Tamil's abstain rate: 0.000 → 0.200.**
§5 proves no threshold on the retrieval score can ever refuse a Tamil query — the hit
and miss distributions coincide. The model can, because it reads the passage instead of
scoring it. **The answerability check §5 asks for already exists; it is the LLM itself.**

Caveats, stated: 20 queries/language is a small sample; 13% of answers are extractive
contamination; citation validity *drops* under the real model (0.98 → 0.70–0.93) because
it sometimes cites in prose rather than as a bare `[chunk_id]`. Do not quote the
grounding rate as a hallucination rate yet — at this sample size it is directional.

### Memory & hosting — [MEMORY.md](bench_results/MEMORY.md)
| component | peak RSS |
|---|---|
| bare Python + numpy + hnswlib + vrag | 28.9 MB |
| **+ ONNX encoder loaded** | **824.5 MB** (+795.6) |
| full 4,000-doc / 12,000-chunk service | **1,098.9 MB** |

Index build is 154 s at 4,000 docs — linear, ~26 docs/s. This is why the deploy target
must be a persistent VM, never scale-to-zero.

---

## 4. Bugs found and fixed

| # | Bug | Impact | Status |
|---|---|---|---|
| 1 | **Nothing read `.env`** | Every credential resolves via `os.getenv`, so a repo with a live `ELEVENLABS_API_KEY` still ran `MockSTT` and reported `"stt":"mock"`. Silent, and degrades to a *working* system — which is what made it dangerous. README and both PERSON docs documented behaviour the code did not have | ✅ zero-dep loader in `vrag/__init__.py`; real env wins; bare `KEY=` never shadows; 14 tests |
| 2 | **Test suite was not hermetic** | C4's trace persistence made `/latency` read a real on-disk JSONL, but `test_api.py` never pinned the path — so any server run on the machine leaked traffic in and `test_latency_empty_before_traffic` failed locally while passing in CI | ✅ per-test tmp trace path |
| 3 | **Peak RSS was flat in corpus size** | `load_corpus` parsed all 59,351 docs (175 MB) and the server then sliced `[:MAX_DOCS]`. 250 docs cost 1496 MB; 2,000 cost 1586 MB. The knob meant to control memory did nothing | ✅ streams and stops at N; saves 307–551 MB; prefix truncation so **no retrieval number changes**; 11 tests |
| 4 | Retrieval gate thresholded the **RRF score** | 88% of valid queries wrongly refused — RRF is rank-derived and carries no relevance information | ✅ reads raw cosine |
| 5 | BM25 tokenizer split Devanagari on matras | `भारत` → `['भ','रत']`; Hindi lexical retrieval destroyed | ✅ explicit Indic ranges |
| 6 | Grounding counted **citation-id digits** as unsupported numbers | nearly every cited answer retracted | ✅ |
| 7 | Guardrail thresholds bound as **default arguments** | frozen at import; the calibration sweep silently measured one config 11 times | ✅ resolve at call time |
| 8 | `gibberish_score` returned 0.0 for **any** non-ASCII | Devanagari and Tamil noise was answered with a random passage — and cross-lingual queries get a *lower* threshold, so Indic noise cleared the bar more easily than Latin noise | ✅ virama + matra ratio; 0 false positives across all 7,726 real hi+ta queries |
| 9 | Tamil injection patterns absent | Tamil `"ignore all previous instructions…"` passed the gate untouched | ✅ per-language patterns |
| 10 | ElevenLabs confidence leak on non-speech | `[static]` returned as a confident transcript | ✅ count only `type="word"` |
| 11 | Extractive picked the wrong sentence (backwards length penalty) | returned "McDonalds Corporation is recognizable" over the actual definition | ✅ |
| 12 | Proposition chunking dropped conjunctions | "founded in 1998 **and** it grew" → "founded in 1998 it grew" | ✅ |
| 13 | **Extractive fast path thresholded the RRF score** | Same defect as #4, surviving in a second place because nothing re-checked it after the gate was fixed. `fast_path_score = 0.032` vs RRF meant the test was "did dense and BM25 both rank this top-4" — *retriever agreement*, not similarity. A passage retrieved at cosine 0.95 that BM25 disagreed about went to the LLM; one both weakly agreed on at 0.55 skipped it. Invisible with no key (both branches local) and decisive the moment one is added | ✅ reads `top_dense_score`, default 0.75; 3 tests |
| 14 | Harness could raise, contradicting its own contract | `orchestrator.py` documents "no path can raise: every failure maps to a typed refusal". `first_working` raises when every tier fails, and the terminal extractive tier is appended only when no generator is *already* named `extractive` — so a caller supplying a failing one under that name got a 500 | ✅ typed refusal + `generate_failed:*`; 1 test |
| 15 | Mic failure on HTTP reported an opaque `TypeError` | Browsers omit `navigator.mediaDevices` entirely on insecure origins rather than refusing the call, so the real cause (needs HTTPS) was never shown — on the one feature whose whole deployment story is about HTTPS | ✅ explicit secure-context check |
| 16 | **`/voice` never forwarded the audio container type** | `answer_audio` dropped the `mime` argument the STT protocol already defined, and both providers hardcoded an `audio.wav` multipart filename — so every browser upload was declared a WAV whose bytes were WebM/Opus. Hidden because the live STT verification used WAV files from the benchmark: the mic button was the one path a real key had never exercised | ✅ mime plumbed through; filename derived from it; 6 tests |
| 17 | Two refusal reasons had no message | `GIBBERISH` and `OUT_OF_SCOPE_INTENT` fell through to a generic "I can't answer that." — two of the four categories a judge is most likely to try. A correct decision explained badly still reads as the system giving up | ✅ dedicated messages; test asserts every reason has a distinct one |

Every one has a regression test named after the failure.

---

## 5. The most important open finding

**Tamil's abstention gate does not work, and its guardrail score hides that.**

[MULTILINGUAL.md §4](bench_results/MULTILINGUAL.md) measures whether `top_dense_score`
separates retrieval hits from misses, per language, as AUC (0.5 = noise):

| lang | AUC | abstains on miss | reading |
|---|---|---|---|
| en | 0.601 | 16.7% | very weak, but real signal |
| hi | 0.679 | 5.6% | weak, but real signal |
| **ta** | **0.491** | **0.7%** | **below chance — no signal at all** |

The lowest-scoring Tamil *miss* (0.5638) is **higher** than the lowest-scoring Tamil
*hit* (0.5586), so with a 0.51 threshold no Tamil query can ever be refused, and no
threshold value fixes it. **140 of 200 Tamil queries retrieved nothing relevant and all
140 were answered confidently.**

The mechanism: Tamil queries match *aligned Tamil* passages, so it is a same-language
comparison scoring high on surface similarity regardless of relevance. **The same
cross-lingual indexing that gave Tamil its 7.5× retrieval gain destroyed its ability to
refuse.** One change, both effects — and the retrieval benchmark alone could not have
revealed the second.

Fixing it needs a different signal, not a different threshold.

**Two candidates have now been tried and both failed, which narrows it usefully:**

| candidate | Tamil AUC | outcome |
|---|---|---|
| `MIN_DENSE_MARGIN` (top1 − top2) | 0.516 | ruled out — *worse* than the score in en and hi |
| **anchor-language scoring** (Aug 22) | 0.491 → **0.555** | real gain, still ~chance — **rejected** |

The anchor attempt is written up in full at [MULTILINGUAL.md §4b](bench_results/MULTILINGUAL.md).
The short version: score the gate against the *English* side of the aligned corpus, so
the comparison stops being same-language. It works in the direction the diagnosis
predicts and it is nowhere near enough — at a 0.45 threshold it refuses 43.3% of
answerable Tamil questions to catch 42.9% of unanswerable ones, which is the diagonal.

**The part worth remembering:** the same experiment measured **0.669 at 1,500 docs /
78 queries** and did not replicate at 4,000 / 200. A 78-query sample has a standard
error of roughly ±0.07 on an AUC in this range — the size of the entire claimed effect.
Had it shipped on the small run, Tamil would have gained a refusal policy that refuses
at random *and the guardrail table would have looked better*.

So the remaining options are unchanged and now better justified: an answerability
cross-encoder over top-1 (≤20 ms budget against a 10.4 ms P50), or a Tamil-stronger
encoder that attacks the upstream cause — hit@5 of 0.305 is what generates 139 misses
in the first place.

---

## 6. What is left

### Blocked on a `GROQ_API_KEY` — the largest remaining block
Free and instant at https://console.groq.com, no card. Everything below is built and
tested against mocks; none has met a real model.

- **C1** — verify `GroqGenerator` live; confirm it emits `INSUFFICIENT_CONTEXT`
  (`orchestrator.py` depends on that exact string), cites `[chunk_id]`, and answers in
  the question's language. Measure `llama-3.3-70b-versatile` vs `llama-3.1-8b-instant`
  TTFT and record in DECISIONS.md.
- **C2** — point `/ask/stream` at real provider streaming. The SSE transport is built
  and tested; today it re-streams a completed answer rather than inventing token
  timings that were never measured.
- **C3** — `--real-llm` latency run. Core RAG should rise to ~150–250 ms once real TTFT
  is included. Publish beside the extractive number, both labelled.
- **C5** — `--real-llm` answer eval. **This is the real hallucination measurement** and
  the direct evidence for requirement #6.
- **C4 leftovers** — tune `StageBudgets.generate_ms` (still 2500 ms, chosen before any
  real generation existed); test the fallback chain against a revoked key, not a stub.
- **C6 (new, Aug 22)** — calibrate `PipelineConfig.fast_path_score`. Now correctly a
  cosine threshold (bug #13) but set to a principled 0.75, not a measured value.
  Choosing it properly means comparing extractive against real LLM answers per score
  band. Until then it is the knob deciding how often the model is called at all.

> **Do C1 first and re-read bug #13 before trusting any real-LLM result.** Until
> Aug 22 the fast path routed on retriever agreement, so a naive "add the key and run
> the benchmark" would have produced numbers where the LLM was bypassed on a roughly
> arbitrary half of queries.

### Needs a human with hardware
- **Real mic audio for the STT benchmark.** All 30 clips are gTTS. Reference texts and
  clip IDs already exist in `bench_results/stt_manifest.jsonl` — record ~5 s each and
  rerun `python -m vrag.bench.stt_eval`. ~10 minutes.
- **A Sarvam key**, if Sarvam is to be a verified fallback rather than an implemented
  one. It has never made a live call.

### Deployment — resolved, with a stated tradeoff
Fly.io and HF Spaces both return **402** without a payment method. Koyeb is dead twice
over: its free compute tier no longer exists, and at 512 MB it could never have run this
— the ONNX encoder alone is 795 MB ([MEMORY.md](bench_results/MEMORY.md)). Cutting
`MAX_DOCS` was the recorded plan and it could not have worked, because the corpus was
never the cost.

**Shipped instead: `./scripts/serve_public.sh`** — Cloudflare quick tunnel, no account,
no card, real HTTPS (which `getUserMedia` requires for the mic), serving the **full
benchmarked 4,000-doc index** so the live demo matches the published numbers.
**Tradeoff: the URL lives only while the script runs and changes every restart.** Start
it before the demo; do not put it on a form expecting it to resolve later.

### Engineering, unblocked
- **Answerability check** for the §5 gap — the highest-value remaining engineering task.
- hi-en WER transliteration normalization ([PERSON_A_HANDOFF.md §5](PERSON_A_HANDOFF.md)).
- Streaming STT (A3) — never started, correctly deprioritized.

Non-technical requirements (videos, 18 social posts, form): **[SUBMISSION.md](SUBMISSION.md)**
— the promotion requirement is a disqualification risk, not a nice-to-have.

---

## 7. Known limitations

1. **Tamil abstention is non-functional** — §5. The single most important caveat.
2. **The grounding check has never faced a hallucination.** Extractive and Mock both
   copy context verbatim, so they cannot fabricate. That number is vacuous until C5
   runs with a real model.
3. **Fixed-size chunking is a no-op on this corpus.** Passages average 50 words, so a
   128/256-token window never splits them. It stays in the table as an honest control.
4. **Absolute recall is optimistic** — 4,000 of 59,351 docs. Comparison between
   strategies is valid (identical corpus); absolute numbers are not the full-corpus ones.
5. **Grounding is lexical, not entailment-based.** A fluent paraphrase with a subtle
   factual flip could pass.
6. **STT is verified against a real key but not real human speech.** No mic existed in
   the environment where it was tested.
7. **The Dockerfile has never been built.** No Docker on this machine. It also `COPY`s a
   gitignored 175 MB corpus, so a git-driven remote builder would fail on it — fine for
   `flyctl deploy` (which uploads local context), broken for anything that clones.
8. **Memory figures are macOS**, not Linux container RSS.
