# PERSON A — Voice Input & Deployment

**Scope:** speech-to-text, the web frontend, and getting the service running on a public
URL. Entirely self-contained — you do not need anything from B or C.

**Files you own:** `src/vrag/stt/**` · `web/**` · `Dockerfile` · `src/vrag/bench/stt_eval.py` · `tests/test_stt.py`
**Do not edit:** `src/vrag/contracts.py` (shared, frozen) or anything owned by B/C — see [OWNERSHIP.md](OWNERSHIP.md)

**Read first:** [CONTEXT.md](CONTEXT.md) → `src/vrag/stt/base.py`

---

## Setup (10 min)

Get your own keys — free tier, no approval needed:
1. **https://elevenlabs.io** → Profile → API key
2. **https://www.sarvam.ai** → dashboard → API subscription key
   *(Free credit amount is unclear — sources say ₹100 or ₹1,000. Check on signup; it caps
   how much audio you can benchmark in A2.)*

```bash
cp .env.example .env      # then fill in your two keys
.venv/bin/python -m pytest tests/ -p no:warnings   # confirm baseline is green
```

The rest of the pipeline already works with `MockSTT`, so you can develop against a
functioning system from minute one.

---

## A1. Make the STT providers actually work (~2 h)

Both `src/vrag/stt/elevenlabs.py` and `sarvam.py` are implemented against the
`STTProvider` protocol — but **written from documentation and never run against the live
API.** Assume the request format is wrong until you see a real transcript.

Record ~5 s of speech as `sample.wav` (16 kHz mono), then:

```bash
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

Expect to fix: multipart field names, auth header names, response JSON keys.

**Confidence mapping needs real attention.** `MIN_TRANSCRIPT_CONFIDENCE = 0.55` gates the
"I didn't catch that, could you repeat?" refusal.
- **ElevenLabs** returns per-word logprobs which we average into 0–1 — verify that mapping
  produces sane values on both clear and mumbled audio.
- **Sarvam**'s REST response carries no confidence at all and is currently hardcoded to
  0.9, which means that guardrail is effectively **disabled** under Sarvam. If you make
  Sarvam the default, say so explicitly.

**Deliverable:** `tests/test_stt.py` — mock the HTTP layer (`urllib.request.urlopen`) and
assert that a realistic provider response parses into a correct `Transcript`. Keep it
offline so it runs in the normal suite.

---

## A2. STT head-to-head benchmark (~3 h)

The brief says "pick one." Picking one **with evidence** is strictly better. Create
`src/vrag/bench/stt_eval.py`.

**Method:**
1. Record **30 spoken queries** drawn from `data/corpus/queries.jsonl`
   (fields `query_en` and `query_hi`):
   - 10 English · 10 Hindi · 10 code-mixed Hinglish
     (e.g. *"mujhe corporation ka definition batao"*)
2. Keep the exact reference text for each clip.
3. Send **identical audio** to both providers.
4. Measure per clip: **WER** (word error rate) and **wall-clock latency**.
5. Report P50/P70/P100 latency and mean WER, **split by language**.

**Why this is worth doing properly.** The current default is ElevenLabs because measured
TCP RTT to both providers is effectively identical (53.0 ms vs 52.2 ms — the "India
hosting is faster" assumption was tested and disproved, see `docs/DECISIONS.md` D-007) and
ElevenLabs publishes real latency figures where Sarvam publishes none.

**But Sarvam is Indic-specialized and this is an Indic dataset.** If Sarvam wins Hindi or
Hinglish WER by a meaningful margin, that is a legitimate reason to switch — and switching
is one env var:
```
STT_PROVIDER=sarvam
```

Write results to `bench_results/STT.md` and update D-007 with what you measured.

---

## A3. Real-time streaming STT (~4 h — only after A1 and A2 work)

`/voice` currently uploads a complete audio file and waits, so STT latency is the whole
clip duration plus processing. Streaming transcribes *while* the user speaks.

- **ElevenLabs Scribe v2 Realtime** — WebSocket, ~150 ms p50, partial results
- **Sarvam `saaras:v3-realtime`** — WebSocket, `stream_type=fast`, ms-level VAD tuning

This is the largest perceived-latency win available anywhere in the project, and also the
riskiest work in your track. **A working slow path beats a broken fast one** — do not
start until the file-upload path is solid.

Keep it behind the same `STTProvider` interface so nothing else has to change.

---

## A4. Frontend (~3 h)

`web/index.html` works today: mic capture via `MediaRecorder`, live latency HUD,
citations, typed refusal badges. Improve:

- [ ] **Language toggle** (en-IN / hi-IN) wired to the `language` form field on `/voice`
- [ ] **Recording indicator** — waveform or level meter, not just a pulsing button
- [ ] **Partial transcripts** rendered live (requires A3)
- [ ] **Mobile layout** — assume it gets opened on a phone
- [ ] **Error states** — mic permission denied, server unreachable, empty result
- [ ] Keep the **latency HUD prominent**. It demonstrates the latency work visually in
      about three seconds, which no amount of prose achieves.

The HUD reads `/latency`, which is already live and computed from real traffic.

---

## A5. Deployment (~3 h)

**Hard constraint: a persistent VM, never serverless.** The index is built once at
startup (~145 s for 4,000 docs) and held in RAM. On serverless, every cold start rebuilds
it and P100 becomes seconds. This is a documented design constraint in `docs/LATENCY.md`.

**Recommended:** Fly.io (Mumbai `bom`) or Railway (Singapore) — closest regions.

- [ ] `Dockerfile` — `python:3.12-slim`, install deps, `COPY` the built corpus, run uvicorn
- [ ] **Bake the ONNX model into the image.** First download is ~30 s; that must not land
      on a user's first request.
- [ ] Set `MAX_DOCS` (4,000 is benchmarked — larger means slower startup, better recall)
- [ ] Health check against `/health`, which reports `ready`
- [ ] **Allocate ≥2 GB memory** — 8,000 chunks × 384 dims plus the ONNX runtime
- [ ] **HTTPS is mandatory.** `getUserMedia` refuses to run on plain HTTP — if the mic
      silently fails in the browser, this is why.
- [ ] Verify `/`, `/ask`, `/voice`, `/health`, `/latency` all respond on the public URL
- [ ] Test from a **phone on mobile data**, not just your laptop on wifi

---

## Priority

| # | Task | Est. | Note |
|---|---|---|---|
| 1 | A1 make STT work | 2 h | nothing else in your track matters until this does |
| 2 | A5 deployment | 3 h | the live service |
| 3 | A2 STT benchmark | 3 h | evidence for the provider choice |
| 4 | A4 frontend | 3 h | quality |
| 5 | A3 streaming STT | 4 h | only if time remains |

**If short on time, cut A3 and most of A4.**
