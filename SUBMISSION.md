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

## One rule for both videos

State the latency framing exactly as written in [docs/LATENCY.md](docs/LATENCY.md):
core RAG P50 **14.3 ms** / P100 **172.6 ms**, and say plainly that true voice-to-answer
including STT and a real LLM is **~450–700 ms**.

**Do not claim an unqualified "under 200 ms end to end."** It isn't true, a judge will
ask, and being caught overstating costs far more than the number gains.

## Before freezing

- [ ] `pytest tests/` green
- [ ] Live link works from a **phone on mobile data**, not just a laptop on wifi
- [ ] Mic works on the deployed URL (**HTTPS required** — `getUserMedia` refuses plain HTTP)
- [ ] README numbers match `bench_results/` exactly — no stale figures
- [ ] `.env` not committed; no keys in history (`git log -p | grep -i api_key`)
- [ ] A fallback recorded demo uploaded in advance, in case the live link is down during judging

**Freeze 6:00 PM IST on Aug 22.** Submit once, after freeze.
