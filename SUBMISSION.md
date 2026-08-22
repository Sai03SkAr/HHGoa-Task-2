# Submission Requirements (non-technical)

Kept separate from the technical work files so [PERSON_A.md](PERSON_A.md),
[PERSON_B.md](PERSON_B.md) and [PERSON_C.md](PERSON_C.md) stay purely engineering.

**Deadline: Aug 22, 2026, 11:59 PM IST. No resubmissions.**

---

## Checklist

- [ ] Submission form — https://forms.gle/MNvCjcv23Hn2Eeu58
- [ ] GitHub repo link
- [ ] Live working link
- [ ] Video 1 — team/process, **90 seconds** (process, not the product)
- [ ] Video 2 — demo of the project working end to end

## Promotion — mandatory, and a disqualification risk

Both videos → **Instagram + X + LinkedIn**, by **every member individually** (not one
shared team post). **At least one Instagram account must be public.** Every post must
include **#RAGInGoa**.

That is **18 posts** — 3 people × 3 platforms × 2 videos. Collect screenshots as proof.

## ⚠️ The live link needs a plan — read this before filling the form

The deployed URL comes from `./scripts/serve_public.sh` (Cloudflare quick tunnel). Every
free container host was tried and rejected on measurement, not laziness — Fly.io and HF
Spaces both 402 without a card, and Koyeb's 512 MB could never fit a 795 MB ONNX encoder
([bench_results/MEMORY.md](bench_results/MEMORY.md)). The tunnel is a real public HTTPS
URL serving the full benchmarked index, **but:**

- **The URL changes on every restart**, and
- **it is live only while the script is running on the laptop.**

So the order of operations on submission day is not optional:

1. Start `./scripts/serve_public.sh` **first** and leave it running. Index build is
   ~154 s; wait for the printed URL (the script will not expose one until `/health`
   reports ready).
2. Paste **that** URL into the form, then **do not restart the script.**
3. Keep the laptop awake and online — `caffeinate -i` — through judging.
4. Have the fallback recorded demo uploaded already, and put its link in the form
   description too. If the tunnel dies, that video is the submission.

If anyone on the team is willing to put a card on Fly.io, `Dockerfile` and `fly.toml`
are already written for a 2 GB Mumbai machine and this whole problem disappears. Note
the Dockerfile has **never been built** (no Docker on the dev machine) and it `COPY`s a
gitignored 175 MB corpus, so budget time to fix and verify the build first.

## Two rules for both videos

**1. State the latency framing exactly as written in [docs/LATENCY.md](docs/LATENCY.md):**
core RAG P50 **14.3 ms** / P100 **172.6 ms**, and say plainly that true voice-to-answer
including STT and a real LLM is **~450–700 ms**.

**Do not claim an unqualified "under 200 ms end to end."** It isn't true, a judge will
ask, and being caught overstating costs far more than the number gains.

**2. Do not claim the guardrails are 100%.** The accurate sentence, which is also the
more impressive one:

> *"Adversarial inputs — injection, unsafe, out-of-corpus, gibberish — are caught 100%
> in all three languages. We then measured whether the gate can catch a legitimate
> question that retrieval simply failed to answer, and it's weak: AUC 0.62 in English,
> 0.67 in Hindi, and 0.49 — below chance — in Tamil. The same cross-lingual indexing
> that gave Tamil a 7.5× retrieval gain destroyed its ability to refuse."*

That is a team that measured its own failure mode, which reads far better than a
suspiciously perfect table. Detail: [bench_results/MULTILINGUAL.md §4](bench_results/MULTILINGUAL.md).

## Before freezing

> **The human-only half of this list now lives in [YOUR_TASKS.md](YOUR_TASKS.md)**,
> written in plain language with step-by-step instructions — the Groq key, both
> videos, the 18 posts, the form, and the exact order to start the live link in.
> Work from that file; this one is the technical record.

- [x] `pytest tests/` green — **420 passing, 0 failing** (Aug 22, on merged `main`)
- [x] All branches merged into `main` — `sai`, `sai-person-c`, `johniton`, `harsh`
      and `origin/sai` were all ancestors of `harsh`; `main` fast-forwarded cleanly
      with nothing stranded
- [x] Second review pass on the merged tree — three further defects found and fixed
      (progress.md §4, bugs 13–15). Bug #13 matters most: the extractive fast path
      was routing on the RRF score, so **adding a Groq key before that fix would have
      bypassed the model on a roughly arbitrary half of all queries**
- [x] `.env` not committed; no keys in history — verified clean
- [x] Public HTTPS URL verified end to end: all endpoints 200, all guardrail categories
      refusing, core RAG 12–27 ms at the full 4,000 docs
- [ ] Live link works from a **phone on mobile data**, not just a laptop on wifi
- [ ] **Mic works on the deployed URL** (HTTPS required — `getUserMedia` refuses plain
      HTTP; the tunnel provides it, but click the mic button once and confirm)
- [ ] README numbers match `bench_results/` exactly — no stale figures
- [ ] A fallback recorded demo uploaded in advance, in case the live link is down
- [ ] Decide what to say about the real-LLM path if `GROQ_API_KEY` never lands — the
      honest line is *"the extractive fallback tier is what answers in this demo; the
      Groq→Cerebras chain is implemented and tested but has not met a real model"*

**Freeze 6:00 PM IST on Aug 22.** Submit once, after freeze.
