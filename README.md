# Voice-Enabled RAG — HH Goa 2026, Task 2

Speak a question in **English or Hindi**, get a grounded, cited answer — or an
explicit refusal when the system shouldn't answer.

> **Start here:** [plan.md](plan.md) — design & rationale · [progress.md](progress.md) — live status, results, known bugs · [docs/DECISIONS.md](docs/DECISIONS.md) — decision log

---

## Quick start

```bash
uv venv --python 3.12 .venv
uv pip install pydantic pytest fastapi uvicorn httpx numpy hnswlib fastembed datasets python-multipart
.venv/bin/python -m pytest tests/          # 200+ tests, fully offline
```

Run the server (works with **no API keys** — mocks stand in for STT and the LLM):

```bash
MAX_DOCS=4000 PYTHONPATH=src .venv/bin/python -m uvicorn vrag.api.server:app --port 8000
```

Then open http://localhost:8000

---

## What this is

| Requirement | Implementation |
|---|---|
| Voice input | ElevenLabs Scribe (default) or Sarvam, one interface, one env var apart |
| Chunking | **9 strategies**, scored against real relevance labels — not one naive split |
| < 200ms | Met on an explicitly-scoped clock, with the full chain published beside it |
| P50/P70/P100 | Per-stage, cold and warm, 200+ queries |
| Harness | Typed stages, retries, circuit breakers, fallback chain, per-request traces |
| Guardrails | 4 layers, typed refusals, scored on a 36-case red-team set |

**Dataset:** [`ai4bharat/MSMARCO-XI`](https://huggingface.co/datasets/ai4bharat/MSMARCO-XI) — 59,351 deduplicated passages and 3,863 **labelled** eval queries, built from the 461.9 MB Hindi validation shard (never the full 55.6 GB).

---

## The two things that make this build different

**1. The relevance labels are used.** MSMARCO-XI ships `passages.is_selected` — a
binary relevance judgment per (query, passage). So the chunking bake-off produces
Recall@k / MRR / nDCG per strategy, and the shipped configuration is chosen by
evidence rather than taste. The naive fixed-size splitter is kept in the table as a
control, so we report what we beat.

**2. The latency claim is scoped, not inflated.** Literal mic-to-answer under 200ms
is not achievable — STT alone is ~150ms p50 and the fastest LLM TTFT is ~100–150ms.
We hit <200ms on the core RAG window (transcript → first token), measure retrieval at
**~10–11ms p50**, and publish the true end-to-end number next to it. See
[docs/LATENCY.md](docs/LATENCY.md).

---

## Reproduce the numbers

```bash
# one-time: fetch the Hindi validation parquet and build the corpus
.venv/bin/python -c "from huggingface_hub import hf_hub_download; \
  print(hf_hub_download('ai4bharat/MSMARCO-XI', 'validation/hinval.parquet', repo_type='dataset'))"
PYTHONPATH=src .venv/bin/python -m vrag.data.ingest --parquet <path printed above> --max-queries 6000

# chunking bake-off across all 9 strategies, English + Hindi
PYTHONPATH=src .venv/bin/python -m vrag.bench.retrieval_eval --queries 200 --docs 4000 --hindi

# latency percentiles, per stage, cold + warm
PYTHONPATH=src .venv/bin/python -m vrag.bench.latency --queries 200

# guardrails: abstention precision/recall + false-abstention rate
PYTHONPATH=src .venv/bin/python -m vrag.bench.guardrail_eval

# calibrate the abstention threshold against real data
PYTHONPATH=src .venv/bin/python -m vrag.bench.guardrail_eval --sweep

# network RTT to each API provider (no keys required)
.venv/bin/python scripts/measure_rtt.py
```

Results land in `bench_results/`.

---

## API

| Endpoint | Purpose |
|---|---|
| `POST /ask` | `{"query": "..."}` → answer, citations, per-stage timings |
| `POST /voice` | audio upload → STT → answer |
| `GET /health` | readiness, index size, active providers |
| `GET /latency` | live P50/P70/P100 from accumulated traces |
| `GET /stats` | cache hit rate, trace count |

---

## API keys (optional)

Everything runs without them. Copy `.env.example` to `.env` to enable the live path:

```
ELEVENLABS_API_KEY=    # STT (default provider)
SARVAM_API_KEY=        # STT (alternate; set STT_PROVIDER=sarvam)
GROQ_API_KEY=          # generation; falls back to local extractive without it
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
  bench/           retrieval · latency · guardrail evaluation
  api/             FastAPI server
tests/             200+ tests, no network required
```
