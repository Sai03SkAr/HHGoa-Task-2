# Person A — Handoff: What's Not Done and Why

**Branch:** `johniton` · **Written:** Aug 20, 2026 · **For:** whoever picks up deployment next

This is not a "todo list" — everything below was actually attempted, and failed for a
specific, recorded reason. Read the reason before retrying the same thing; two of these
are dead ends unless a real-world constraint changes (the user does not want to pay for
anything), and retrying them as-is will just burn more time hitting the same wall.

---

> ## ✅ RESOLVED Aug 21 — read this before §1
>
> **§1 below is kept as the record of what was tried; its conclusion is now
> superseded.** There is a live public HTTPS URL: `./scripts/serve_public.sh`
> opens a Cloudflare quick tunnel — no account, no card, no container — serving
> the **full benchmarked 4,000-doc index**, verified end-to-end over the public
> internet (all endpoints 200, every guardrail category refusing correctly, core
> RAG 12–27 ms). Tradeoff: the URL lives only while the script runs and changes
> on every restart.
>
> **The Koyeb next-step in §1 was measured and is impossible.** It was recorded
> as "genuinely unknown, not confirmed-impossible" — it is now confirmed
> impossible, for a reason the plan had backwards. Peak RSS is **flat in corpus
> size** (250 docs → 1496 MB, 2,000 docs → 1586 MB), because the **ONNX encoder
> alone costs 795 MB** while hnswlib costs 0.5 MB to import. `fly.toml`'s comment
> attributing the 2 GB floor to "hnswlib holds 8,000 chunks × 384 dims" had the
> two components the wrong way round. Cutting `MAX_DOCS` could never have fit
> 512 MB because the corpus was never the cost. (Independently: Koyeb has since
> dropped its free compute tier entirely.) Full breakdown:
> [bench_results/MEMORY.md](bench_results/MEMORY.md).
>
> A real defect fell out of measuring this: `load_corpus` parsed all 59,351
> documents and the server then sliced `[:MAX_DOCS]`, so startup paid for the
> whole 175 MB corpus regardless. Fixed; saves 307–551 MB.

## 1. Live public URL (A5 deployment) — ~~NOT DONE, actively blocked~~ SUPERSEDED, see above

**Status:** `Dockerfile`, `.dockerignore`, `fly.toml` are all written, correct, and
committed. The service has never actually run outside this sandbox. There is no URL.

### What was tried and why it failed

**Attempt 1: Fly.io**
- Auth: `flyctl auth login` failed first (`requires an interactive terminal` — this
  sandbox is headless). Worked around it with a personal access token in `.env` as
  `FLY_API_TOKEN`, sourced via `flyctl auth whoami` — that part succeeded.
- Deploy: `flyctl apps create vrag-hhgoa2026 --org personal` failed with:
  ```
  Error: We need your payment information to continue! Add a credit card or buy credit:
  https://fly.io/dashboard/johniton/billing
  ```
  This is a hard `402`, not a soft nag banner — Fly.io requires a card on file to create
  an app at all, even to stay within free-tier usage. **User explicitly said no card,
  anywhere, at all.** Dead end unless that changes.

**Attempt 2: Hugging Face Spaces (Docker SDK)**
- Chosen specifically because it's referenced elsewhere in this repo (`HF_TOKEN` in
  `.env.example`, used for corpus downloads) and was believed to have a free Docker
  tier — this belief was **wrong**, found out live:
  ```python
  huggingface_hub.errors.HfHubHTTPError: Client error '402 Payment Required' for url
  'https://huggingface.co/api/repos/create'
  ...
  Static Spaces are free for everyone, but hosting Gradio and Docker Spaces on free
  cpu-basic requires a PRO subscription. Subscribe at https://huggingface.co/pro
  ```
  Static Spaces (plain HTML/JS, no backend) are free, but useless here — this app needs
  a running container (FastAPI server, in-RAM HNSW index, ONNX encoder), not static
  files. **This was my mistake**: I assumed HF Spaces' free tier still covered Docker
  hosting without checking first, and only found out it doesn't by actually trying it
  (`huggingface_hub`'s `create_repo(..., repo_type="space", space_sdk="docker")` call).
  Dead end unless HF's pricing changes or the user accepts PRO.

**Attempt 3: Koyeb — explored, not finished**
- Verified via Koyeb's own docs/community posts (not blog spam — see the caveat below)
  that their free tier genuinely does not require a card for most signups (they only ask
  for one if their bot-detection can't otherwise verify you're human).
- **The blocker here is a real technical constraint, not payment**: Koyeb's free instance
  is 512MB RAM / 0.1 vCPU. This app's own documented floor is **≥2GB** (`fly.toml`'s
  comment: *"hnswlib holds 8,000 chunks × 384 dims in RAM alongside the ONNX runtime"*).
  512MB will very likely not fit even a heavily reduced corpus once the ONNX runtime and
  Python interpreter overhead are counted.
- **Not tried yet**: actually attempting a build with `MAX_DOCS` cut drastically (e.g.
  from 4000 down to ~300-500) to see if it fits in 512MB. This is genuinely unknown, not
  confirmed-impossible. If you want to chase this, that's the next concrete step —
  see "Next steps" below.

### Why I (the AI assistant) couldn't just solve this myself
Every path forward requires a decision only a human can make: either **add a payment
method somewhere** (a real financial/account commitment I should never make on someone's
behalf even if I technically could), or **accept a materially worse deployment** (smaller
corpus, degraded recall numbers vs. the benchmarked 4000-doc results) on a platform that
fits in 512MB free RAM. I do not have the authority or the context to make that tradeoff
call for the team, so it's parked here instead of guessed at.

### Next steps, in order of effort
1. **Cheapest**: ask if anyone on the team has a card they're willing to put on Fly.io —
   the free-tier usage itself should still be genuinely free, the card is identity
   verification, not a charge (unverified claim — confirm actual Fly.io billing behavior
   before trusting it, don't just take a vendor's word for "you won't be charged").
2. **No card, more work**: try Koyeb with `MAX_DOCS` cut hard enough to fit 512MB. Expect
   degraded retrieval quality vs. the benchmarked numbers — would need a note in the
   README/demo explaining the discrepancy so it doesn't look like the benchmarks were
   fabricated.
3. **No deployment at all**: submit with a screen-recorded local demo instead. Deployment
   was explicitly optional scope (PERSON_A.md A5) — the RAG pipeline itself doesn't need
   it, only the "public URL judges can open" nice-to-have does.
4. If you find a platform I didn't try (Render, Railway, Oracle Cloud Free Tier, etc.),
   **verify its card/RAM policy directly against its own current docs before trusting
   any blog post about it** — I got burned once in this exact session trusting a stale
   assumption about HF Spaces, and general web search results for "free hosting no card"
   are mostly SEO/affiliate content, not reliable.

---

## 2. Real human-mic audio for the STT benchmark (A2) — NOT DONE

**Status:** A2 did run for real against the live ElevenLabs key (see `bench_results/STT.md`
and `docs/DECISIONS.md` D-007 Addendum 3) — but all 30 clips were synthesized with gTTS
(Google Text-to-Speech), not recorded from an actual human voice.

**Why:** this sandbox environment has no microphone and no audio input device at all.
There was no way to record real speech here regardless of time spent.

**What this means concretely:** TTS speech is clean, single-speaker, no background noise,
no accent variation, no mic-quality artifacts, no hesitation/filler words. The measured
WER numbers (English 0.034, Hindi 0.245) are close to a best-case ceiling for ElevenLabs
Scribe, not a realistic estimate of accuracy on an actual user's phone mic in a noisy room.

**Next step:** whoever has 10 minutes and a real microphone — record ~5s per clip for the
30 rows already defined in `bench_results/stt_manifest.jsonl` (the reference text and
clip IDs are already there; just replace each `audio_path` with a real recording and
rerun `python -m vrag.bench.stt_eval --manifest bench_results/stt_manifest.jsonl`).

---

## 3. Sarvam live verification — NOT DONE

**Status:** `src/vrag/stt/sarvam.py` is implemented, hardened (the `saaras`/`saarika`
endpoint-model mismatch bug was found and fixed earlier in this branch), and covered by
offline tests — but has never made a real API call. Zero live verification.

**Why:** the task requirement (#1) only asks to pick one provider and justify it with
evidence; ElevenLabs was picked (see `docs/DECISIONS.md` D-007) and verified live. No
Sarvam API key was ever created, so there was nothing to call it with. This was a
deliberate scope decision, not a dropped ball — but it does mean Sarvam is currently an
**unverified claim** in the codebase, not a proven one.

**Next step:** if you want Sarvam as a real fallback (not just implemented-on-paper),
create a Sarvam API key, add `SARVAM_API_KEY=` to `.env`, and rerun
`python -m vrag.bench.stt_eval --manifest bench_results/stt_manifest.jsonl` — it already
auto-detects and benchmarks any provider with a live key present, no code changes needed.

---

## 4. Streaming STT (A3) — NOT STARTED

**Status:** zero code. Not attempted at all.

**Why:** explicitly the lowest-priority item in `PERSON_A.md`'s own time-estimate table
(listed last, "only if time remains"). This was a deliberate, correct deprioritization
given everything else in Person A's scope, not an oversight or a failure.

**Next step:** only worth doing if all of A1/A2/A4/A5 are solid and there's genuinely
spare time before the deadline. Low value relative to effort at this stage.

---

## 5. hi-en (code-mixed) WER scoring — partially resolved, not fully

**Status:** the benchmark runs and reports a number (0.587 mean WER) for the code-mixed
Hinglish clips, but that number is **known to be misleading**, not fixed.

**Why it's misleading:** the 10 hi-en test sentences were hand-authored in pure romanized
Latin script (e.g. `"mujhe corporation ka definition batao"`). ElevenLabs Scribe correctly
transcribes code-mixed audio using **native mixed script** — Hindi words in Devanagari,
English words left in Latin (e.g. `"मुझे corporation का definition बताओ।"`). Word-for-word
that's a *correct* transcription, but raw string-level WER never transliterates across
scripts, so it counts nearly every Hindi word as "wrong" even when it's right.

**Why this wasn't fixed further:** doing it properly needs a transliteration-normalization
step (e.g. converting the Devanagari portions of the hypothesis to Latin, or vice versa,
before diffing) — that means pulling in a transliteration library, handling ambiguous
romanization schemes, and testing it thoroughly. That's real, non-trivial scope, not a
quick fix, and rushing it under time pressure risked introducing a new, subtler bug in
exchange for a "prettier" number. Left honestly documented instead (see the methodology
section baked into `bench_results/STT.md` itself, and `docs/DECISIONS.md` D-007
Addendum 3) rather than silently patched.

**Next step:** if this matters for the submission, look at `indic-transliteration` or
similar libraries, add a normalization step to `_normalize_words()` in
`src/vrag/bench/stt_eval.py`, and add test cases proving it doesn't over-normalize (e.g.
don't accidentally make two genuinely different words look equal).

---

## Everything that IS done (so you don't redo it)

- **A1 STT hardening**: both providers implemented, Sarvam's endpoint/model bug fixed,
  ElevenLabs live-verified against a real key including a real confidence-leak bug found
  and fixed (noise/static audio no longer fakes a confident transcript).
- **A2 STT benchmark**: actually ran, real numbers in `bench_results/STT.md`, a real bug
  in the benchmark's own WER scoring found and fixed along the way.
- **A4 frontend**: language toggle, level meter, mobile layout, error states — all done,
  see `PERSON_A.md`.
- **`johniton` branch is pushed to origin** — visible to the team at
  `github.com/Sai03SkAr/HHGoa-Task-2/tree/johniton`.
- 224 tests passing, 0 failing, fully offline (`pytest tests/`).

Full detail on all of the above: [PERSON_A.md](PERSON_A.md) status table,
[progress.md](progress.md), [docs/DECISIONS.md](docs/DECISIONS.md) D-007.
