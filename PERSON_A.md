# PERSON A — Voice Input & Deployment

**Scope:** speech-to-text, the web frontend, and getting the service running on a public
URL. Entirely self-contained — you do not need anything from B or C.

## Status (branch `johniton`, Aug 18 2026)

Worked this session, in the order below — **honest state, not a completion claim**:

| Task | State | What's verified vs. not |
|---|---|---|
| A1 STT hardening | 🟡 done, unverified live | Fixed a real bug: Sarvam's `/speech-to-text` endpoint was called with a `saaras` (translate) model name instead of `saarika` (transcribe) — see `src/vrag/stt/sarvam.py`. Added HTTP-error body surfacing and env-var model overrides (`ELEVENLABS_STT_MODEL`, `SARVAM_STT_MODEL`). 16 new offline tests in `tests/test_stt.py` prove response *parsing* is correct against realistic payloads. **Still unproven against a live key** — no ELEVENLABS_API_KEY / SARVAM_API_KEY in this environment. Request-shape bugs (field names, auth headers) can only surface with a real call. |
| A2 STT benchmark | 🟡 harness built, never run | `src/vrag/bench/stt_eval.py` — WER + latency, P50/P70/P100 per language per provider, writes `bench_results/STT.md`. `--generate-manifest` samples reference text from the corpus; the 10 Hinglish rows are left as explicit placeholders (the corpus has no code-mixed text — don't fabricate it). **No audio was recorded and no key was available**, so this has never produced a real number. Whoever has a mic and keys: run the two-step workflow in the module docstring. |
| A3 streaming STT | 🔴 not started | Lowest priority per the estimate table below; correctly deferred. |
| A4 frontend | 🟢 done | Language toggle (en-IN/hi-IN, wired to `/voice`'s `language` field), a live level meter during recording (Web Audio `AnalyserNode`, no libraries), a mobile breakpoint at 520px, and explicit error states: mic-permission-denied vs. no-mic-found vs. generic, empty-audio-capture, server-unreachable (health check now polls every 5s and gates `ask()`), and HTTP error bodies surfaced instead of a bare status code. |
| A5 deployment | 🟡 written, unverified | `Dockerfile`, `.dockerignore`, `fly.toml` (Mumbai/`bom`, `min_machines_running=1`, 2GB, health check on `/health`). **Docker is not installed in this sandbox**, so the image has never actually been built or run — treat it as a first draft to build and fix, not a working deploy. |

**The honest gap that remains:** nothing in the STT path has touched a real API or a real microphone. That is the single biggest risk to this track — see A1's original framing below, which is still exactly right.

---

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
