# PERSON A — Voice, Live Deployment & Demo

**You own everything the judge actually sees.** The pipeline behind you already works and
is benchmarked; your job is to put a real microphone on the front of it, get it running
on a public URL, and prove it end to end on video.

**Read first:** [CONTEXT.md](CONTEXT.md) → [progress.md](progress.md)
**Your definition of done:** a judge clicks a link, speaks a question, and gets a cited
answer — without you touching anything.

---

## A0. Get the keys (DO THIS FIRST — everything else waits on it)

Nobody can verify STT until this exists. It is the single hardest blocker in the project.

1. Sign up at **https://elevenlabs.io** → Profile → API key. Free tier is enough.
2. Sign up at **https://www.sarvam.ai** → dashboard → API subscription key.
   *(Sarvam's free credit amount is unclear — sources say ₹100 or ₹1,000. Check on signup
   and tell the team, because it caps how much audio we can benchmark.)*
3. Create `.env` in the repo root:
   ```
   ELEVENLABS_API_KEY=...
   SARVAM_API_KEY=...
   GROQ_API_KEY=...          # get from https://console.groq.com — Person C needs this
   ```
4. **Post both STT keys to the team chat immediately.** Person C cannot measure real
   end-to-end latency without them.

⚠️ `.env` is gitignored. **Never commit keys.** If one leaks, rotate it.

---

## A1. Verify STT actually works (~1 hour)

Both providers are implemented at `src/vrag/stt/elevenlabs.py` and `sarvam.py`, behind
the `STTProvider` protocol. **Neither has ever been run against the real API.** Assume
the request format is wrong until you see a transcript.

```bash
# record ~5s of speech first (any tool), save as sample.wav, 16kHz mono
PYTHONPATH=src .venv/bin/python -c "
from vrag.stt import ElevenLabsSTT, SarvamSTT
audio = open('sample.wav','rb').read()
for p in (ElevenLabsSTT(), SarvamSTT()):
    print(p.name, 'available:', p.available)
    if p.available:
        try: print('  ->', p.transcribe(audio, language='en-IN'))
        except Exception as e: print('  ERR', type(e).__name__, e)
"
```

Expect to fix: multipart field names, auth header names, the response JSON keys. Both
implementations were written from documentation, not from a live response.

**Confidence scores need attention.** ElevenLabs returns per-word logprobs which we
average into a 0–1 confidence; verify that mapping is sane, because
`MIN_TRANSCRIPT_CONFIDENCE = 0.55` in `src/vrag/guardrails/input_gate.py` gates the
"I didn't catch that" refusal. Sarvam's REST response has no confidence at all and is
hardcoded to 0.9 — if you use Sarvam, that guardrail is effectively disabled and you
should say so.

---

## A2. STT head-to-head benchmark (~3 hours) — **a submission deliverable**

The brief says "pick one". We pick one **with evidence**, which is strictly better. This
file does not exist yet — create `src/vrag/bench/stt_eval.py`.

**Method:**
1. Record **30 spoken queries** taken from the eval set
   (`data/corpus/queries.jsonl` → use `query_en` and `query_hi`):
   - 10 English
   - 10 Hindi
   - 10 code-mixed Hinglish ("mujhe corporation ka definition batao")
2. Keep the exact reference text for each.
3. Send identical audio to both providers.
4. Measure per clip: **WER** (word error rate) and **wall-clock latency**.
5. Report P50/P70/P100 latency and mean WER, split by language.

**Why this matters:** the current default is ElevenLabs, chosen because measured network
RTT to both providers is identical (~52 ms) and ElevenLabs publishes real latency figures
while Sarvam publishes none. See `docs/DECISIONS.md` D-007. **But Sarvam is
Indic-specialized and this is an Indic dataset.** If Sarvam wins on Hindi/Hinglish WER by
a meaningful margin, that is a legitimate reason to switch — and switching is one env var:
```
STT_PROVIDER=sarvam
```
Write the result into `bench_results/STT.md` and update D-007 with what you found.

---

## A3. Real-time streaming STT (~4 hours, do after A1–A2)

Right now `/voice` uploads a complete audio file and waits — simple and reliable, but it
means STT latency is the *full* clip duration plus processing. Real-time WebSocket
streaming transcribes *while* the user speaks, so the transcript is ready almost as soon
as they stop.

- ElevenLabs Scribe v2 Realtime: WebSocket, ~150 ms p50, partial results
- Sarvam `saaras:v3-realtime`: WebSocket, `stream_type=fast`, ms-level VAD tuning

This is the single biggest perceived-latency win available in the whole project. It is
also the riskiest piece of work here — **do not start it until A1 and A2 are done and
the file-upload path demonstrably works.** A working slow demo beats a broken fast one.

---

## A4. Frontend polish (~3 hours)

`web/index.html` exists and works: mic capture via `MediaRecorder`, live latency HUD,
citations, typed refusal badges. Improve:

- [ ] **Show partial transcripts** as the user speaks (needs A3)
- [ ] **Waveform / recording indicator** — currently just a pulsing button
- [ ] **Language toggle** (en-IN / hi-IN) wired to the `language` form field
- [ ] **Mobile layout** — judges may open it on a phone
- [ ] **Error states** — mic permission denied, server down, no result
- [ ] Keep the **latency HUD prominent**. It is the most persuasive thing on screen: it
      proves requirements #3 and #4 visually in about three seconds.

---

## A5. Deployment (~3 hours) — **blocks the submission**

Requirement: **a live working link.**

**Non-negotiable: a persistent VM, never serverless.** The index is built once at startup
(~145 s for 4,000 docs) and held in RAM. On serverless, every cold start rebuilds it and
P100 becomes seconds. This is written into `docs/LATENCY.md` as a design constraint —
please don't let anyone "simplify" it onto Vercel/Lambda.

**Recommended:** Fly.io (Mumbai `bom`) or Railway (Singapore). Closest regions to Goa.

- [ ] `Dockerfile` — python:3.12-slim, install deps, `COPY` the corpus, run uvicorn
- [ ] **Bake the ONNX model into the image.** First download is ~30 s; you do not want
      that on the judge's first request.
- [ ] Set `MAX_DOCS` (4000 is benchmarked; larger = slower startup, better recall)
- [ ] Set env vars from `.env` in the host's dashboard
- [ ] Health check hitting `/health`, which reports `ready`
- [ ] **Memory: allocate ≥2 GB.** 8,000 chunks × 384 dims plus the ONNX model.
- [ ] Verify `/`, `/ask`, `/voice`, `/latency` all work on the public URL
- [ ] **HTTPS is mandatory** — `getUserMedia` (the microphone) refuses to run on plain
      HTTP. If the mic doesn't work in the demo, this is why.

---

## A6. Video 2 — the demo (~3 hours)

Show the product working end to end. Suggested beats:

1. **Speak an English question** → transcript appears → cited answer. Point at the
   latency HUD.
2. **Speak a Hindi question** → answer retrieved from **English** passages. Call this
   out explicitly — cross-lingual retrieval is a real differentiator and scores
   R@5 0.647 vs 0.477 without it.
3. **Ask something out-of-corpus** ("what's the weather right now") → system **refuses**,
   with a typed reason. This is requirement #6 on screen: *knows when not to answer*.
4. **Try a prompt injection** → blocked at the input gate in ~0.01 ms.
5. **Show `/latency`** — live P50/P70/P100 from real traffic.

**Say the latency framing exactly as written in `docs/LATENCY.md`.** Core RAG P50 14.3 ms
/ P100 172.6 ms, and state plainly that true voice-to-answer including STT and a real LLM
is ~450–700 ms. **Do not claim an unqualified "under 200ms end to end."** It is not true,
a judge will ask, and getting caught overstating costs more than the number gains.

---

## A7. Promotion — **disqualification risk, not optional**

Both videos → **Instagram + X + LinkedIn**, by **every member individually**, not one
shared team post. **At least one Instagram account must be public.** Every post must
include **#RAGInGoa**.

That is **18 posts** (3 people × 3 platforms × 2 videos). You are the coordinator:

- [ ] Post your own 6
- [ ] Confirm B and C posted theirs (**collect screenshots**)
- [ ] Verify at least one Instagram is public
- [ ] Verify #RAGInGoa on every single post

Do this on freeze day with buffer. A perfect build disqualified on a missing post is the
worst possible outcome.

---

## Priority order

| # | Task | Est. | Blocks |
|---|---|---|---|
| 1 | A0 keys | 30 min | **everything, including Person C** |
| 2 | A1 verify STT | 1 h | A2, A3, demo |
| 3 | A5 deployment | 3 h | submission |
| 4 | A2 STT benchmark | 3 h | a deliverable |
| 5 | A6 demo video | 3 h | submission |
| 6 | A4 frontend polish | 3 h | quality |
| 7 | A3 streaming STT | 4 h | **only if time remains** |
| 8 | A7 promotion | 1 h | **mandatory, freeze day** |

**If you are short on time, cut A3 and most of A4.** A0, A1, A5, A6 and A7 are the ones
that can lose us the submission.
