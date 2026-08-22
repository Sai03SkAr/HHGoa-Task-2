# Voice-Enabled RAG — HH Goa 2026, Task 2

Speak a question in **English, Hindi or Tamil**, get a grounded, cited answer — or an
explicit refusal when the system shouldn't answer.

> **Start here:** [CONTEXT.md](CONTEXT.md) — pick the project up cold · [progress.md](progress.md) — live status, results, known bugs · [plan.md](plan.md) — design & rationale · [docs/DECISIONS.md](docs/DECISIONS.md) — decision log
>
> **Submitting?** [HOW_TO_SUBMIT.md](HOW_TO_SUBMIT.md) — step-by-step runbook · [REMAINING_WORK.md](REMAINING_WORK.md) — everything still open, with costs

---

## Quick start

```bash
uv venv --python 3.12 .venv
uv pip install pydantic pytest fastapi uvicorn httpx numpy hnswlib fastembed datasets python-multipart
PYTHONPATH=src .venv/bin/python -m pytest tests/     # 434 tests, fully offline, ~1s
```

Build the corpus — the parquet symlinks are machine-specific and untracked:

```bash
python scripts/fetch_corpus_data.py hi ta
PYTHONPATH=src .venv/bin/python -m vrag.data.ingest --max-queries 6000 --extra-langs ta
```

Run the server (works with **no API keys** — mocks stand in for STT and the LLM):

```bash
MAX_DOCS=4000 PYTHONPATH=src .venv/bin/python -m uvicorn vrag.api.server:app --port 8000
```

Then open http://localhost:8000. First start builds the index (~180 s at 4,000 docs)
— a startup cost, never a request cost.

### Public HTTPS URL

```bash
brew install cloudflared
./scripts/serve_public.sh
```

No account, no card. HTTPS matters beyond politeness: `getUserMedia` refuses to run on
plain HTTP, so the microphone silently fails on any non-localhost `http://` origin.
Serves the full benchmarked 4,000-doc index, so the live demo matches the published
numbers. **The URL lives only while the script runs and changes every restart.**

---

## What this is

| Requirement | Implementation |
|---|---|
| Voice input | ElevenLabs Scribe (default, live-verified) or Sarvam, one interface, one env var apart |
| Chunking | **9 strategies**, scored against real relevance labels — not one naive split |
| < 200ms | Met on an explicitly-scoped clock, with the full chain published beside it |
| P50/P70/P100 | Per-stage, cold and warm, 200+ queries, live from persisted traces |
| Harness | Typed stages, retries, circuit breakers, Groq→Cerebras→extractive chain, tool loop, SSE streaming |
| Guardrails | 4 layers, typed refusals, red-teamed in **three languages** — with a measured account of where they fail |

**Dataset:** [`ai4bharat/MSMARCO-XI`](https://huggingface.co/datasets/ai4bharat/MSMARCO-XI) — 59,351 deduplicated passages and 3,863 **labelled** eval queries, aligned across English, Hindi and Tamil, built from the per-language validation shards (never the full 55.6 GB).

---

## The three things that make this build different

**1. The relevance labels are used.** MSMARCO-XI ships `passages.is_selected` — a
binary relevance judgment per (query, passage). So the chunking bake-off produces
Recall@k / MRR / nDCG per strategy, and the shipped configuration is chosen by
evidence rather than taste. The naive fixed-size splitter is kept in the table as a
control, so we report what we beat. It turns out to be a **no-op on this corpus** —
passages average 50 words, so a 256-token window never splits anything.

**2. The latency claim is scoped, not inflated.** Literal mic-to-answer under 200ms
is not achievable — STT alone is ~150ms p50 and the fastest LLM TTFT is ~100–150ms.
We hit <200ms on the core RAG window (transcript → first token), measure retrieval at
**~10–13ms p50**, and publish the true end-to-end number next to it. See
[docs/LATENCY.md](docs/LATENCY.md).

**3. We measured where our own guardrails fail, and published it.** Every adversarial
category — injection, unsafe, out-of-corpus, nonsense — is caught **100% in all three
languages**. That is the easy half. The hard half is a *legitimate* question whose
answer retrieval failed to find, and there we measured the abstention signal as AUC and
found it **weak in English (0.601), weak in Hindi (0.679), and below chance in Tamil
(0.491)** — meaning 70% of Tamil questions get a confident wrong answer instead of a
refusal. We then built a candidate fix, measured it, and **rejected our own fix** when
it only reached 0.555 ([§4b](bench_results/MULTILINGUAL.md)) — including catching that
it had looked like 0.669 on a smaller sample and did not replicate.

The cause is the same cross-lingual indexing that gave Tamil a 7.5× retrieval gain: it
makes every Tamil comparison same-language, so similarity stops carrying relevance. One
change, both effects. [MULTILINGUAL.md §4](bench_results/MULTILINGUAL.md).

---

## Reproduce the numbers

```bash
# one-time: fetch the per-language parquets and build the aligned corpus
python scripts/fetch_corpus_data.py hi ta
PYTHONPATH=src .venv/bin/python -m vrag.data.ingest --max-queries 6000 --extra-langs ta

# chunking bake-off across all 9 strategies, three languages
PYTHONPATH=src .venv/bin/python -m vrag.bench.retrieval_eval \
  --queries 200 --docs 4000 --langs en,hi,ta --index-langs hi,ta

# latency percentiles, per stage, cold + warm
PYTHONPATH=src .venv/bin/python -m vrag.bench.latency --queries 200

# guardrails: abstention precision/recall + false-abstention rate, per language
PYTHONPATH=src .venv/bin/python -m vrag.bench.guardrail_eval --docs 4000 --lang ta

# calibrate the abstention threshold against real data
PYTHONPATH=src .venv/bin/python -m vrag.bench.guardrail_eval --sweep

# does the abstention threshold carry any relevance signal? (AUC, per language)
PYTHONPATH=src .venv/bin/python -m vrag.bench.gate_eval \
  --queries 200 --docs 4000 --langs en,hi,ta --index-langs hi,ta

# answer quality against the dataset's gold answers
PYTHONPATH=src .venv/bin/python -m vrag.bench.answer_eval --queries 200 --docs 4000

# peak RSS vs corpus size — what this actually costs to host
PYTHONPATH=src .venv/bin/python scripts/measure_memory.py 250 1000 4000

# network RTT to each API provider (no keys required)
.venv/bin/python scripts/measure_rtt.py
```

Results land in `bench_results/`. Benchmarks **need an idle machine** — timings taken
during other CPU work showed embed inflating from 8 ms to 160 ms purely from contention.

---

## API

| Endpoint | Purpose |
|---|---|
| `POST /ask` | `{"query": "..."}` → answer, citations, per-stage timings |
| `POST /ask/stream` | same, as SSE: `meta` → `token`* → `done` (first-token latency is the claim) |
| `POST /voice` | audio upload → STT → answer |
| `GET /health` | readiness, index size, active providers, indexed languages |
| `GET /latency` | live P50/P70/P100 from persisted traces (survives restart) |
| `GET /stats` | cache hit rate, trace count |

---

## API keys (optional)

Everything runs without them — mocks stand in for STT and the LLM, so the demo answers
with no credentials at all. Copy `.env.example` to `.env` to enable the live path:

```
ELEVENLABS_API_KEY=    # STT (default provider)
SARVAM_API_KEY=        # STT (alternate; set STT_PROVIDER=sarvam)
GROQ_API_KEY=          # generation; falls back to local extractive without it
CEREBRAS_API_KEY=      # second tier of the fallback chain
```

`.env` is loaded automatically on import. **Real environment variables always win over
the file**, so `GROQ_API_KEY=x uvicorn ...`, CI secrets and container `-e` flags all
override it, and a deployment needs no `.env` at all.

Check what actually resolved — this is the honest answer, not what is on disk:

```bash
curl -s localhost:8000/health    # {"llm":"groq","stt":"elevenlabs",...}
```

---

## Layout

```
src/vrag/
  contracts.py     Typed models crossing every stage boundary
  chunking/        Indic-safe splitting + 9 strategies
  embed/           Local ONNX encoder (query path + bulk path)
  index/           HNSW dense · BM25 lexical · RRF hybrid
  guardrails/      input gate · retrieval gate · grounding check
  harness/         orchestrator · retries/breakers · semantic cache
  llm/  stt/       provider implementations + mocks
  bench/           retrieval · latency · guardrails · gate discrimination ·
                   answer quality · STT word error rate
  api/             FastAPI server
tests/             434 tests, no network required
```
