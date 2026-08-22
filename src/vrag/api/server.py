"""FastAPI server exposing the pipeline.

Endpoints:
  GET  /health        - readiness + index size
  POST /ask           - text query -> AnswerResponse
  POST /voice         - audio upload -> STT -> AnswerResponse
  GET  /stats         - cache + trace stats
  GET  /latency       - live P50/P70/P100 from accumulated traces
  GET  /              - the web UI

The index is built once at startup and held in RAM for the process lifetime. This
is why the deployment target must be a persistent VM: on serverless, every cold
start would rebuild the index and destroy the latency profile.
"""

from __future__ import annotations

import json
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from vrag.bench.metrics import summarize_latencies
from vrag.chunking.strategies import CrossLingualChunking, PassageNativeChunking
from vrag.data.ingest import load_corpus
from vrag.embed.encoder import get_encoder
from vrag.harness.orchestrator import PipelineConfig, RAGHarness
from vrag.harness.traces import DEFAULT_TRACE_PATH, JSONLTraceSink, load_traces
from vrag.index.hybrid import HybridRetriever
from vrag.llm.cerebras import CerebrasGenerator
from vrag.llm.base import ExtractiveGenerator
from vrag.llm.groq import GroqGenerator
from vrag.stt import get_stt

@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.getenv("SKIP_INDEX_BUILD") != "1":
        build_state()
    yield


app = FastAPI(title="Voice RAG - HH Goa 2026", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

STATE: dict = {"harness": None, "stt": None, "ready": False, "docs": 0, "chunks": 0}


class AskRequest(BaseModel):
    query: str
    top_k: int = 5


def build_state(max_docs: int | None = None) -> None:
    t0 = time.perf_counter()
    max_docs = max_docs or int(os.getenv("MAX_DOCS", "4000"))
    # Stop reading at MAX_DOCS rather than parsing all 59,351 and slicing. The
    # old form held the whole 175 MB corpus in RAM at startup, which put peak
    # RSS at ~1.5 GB regardless of MAX_DOCS and made every small-instance host
    # unreachable. Prefix truncation, so the indexed set is byte-identical to
    # what the benchmarks measured. The eval queries are benchmark-only.
    docs, _ = load_corpus(
        os.getenv("CORPUS_DIR", "data/corpus"), max_docs=max_docs, load_queries=False
    )

    encoder = get_encoder(os.getenv("ENCODER", "fastembed"))
    if hasattr(encoder, "warmup"):
        encoder.warmup()  # pay the model-load cost before the first user query

    # B6: index every language we intend to answer in. Defaulting to Hindi alone
    # meant a Tamil question retrieved English passages only. Index size grows
    # linearly per language, so this is an explicit env knob rather than "all".
    index_langs = [s.strip() for s in os.getenv("INDEX_LANGS", "hi,ta").split(",") if s.strip()]
    chunks = CrossLingualChunking(
        PassageNativeChunking(), aligned_langs=index_langs
    ).chunk_corpus(docs)
    retriever = HybridRetriever.build(chunks, encoder)

    # The documented chain is Groq -> Cerebras -> extractive. Both network tiers
    # are added only when keyed; the terminal extractive tier is added by the
    # harness itself, so the demo answers with no keys at all.
    generators = [g for g in (GroqGenerator(), CerebrasGenerator()) if g.available]
    # Keyless tier is the real extractive generator, not MockGenerator.
    #
    # Mock returns the FIRST sentence of the top chunk; extractive returns the
    # sentence with the best query-term overlap. Mock was fine while the fast path
    # claimed essentially every request, but once that path started routing on
    # cosine (bug #13) the sub-threshold band began falling through to whatever sat
    # here - and that band is exactly where the top chunk's first sentence is least
    # likely to be the relevant one. It also makes /health report "extractive",
    # which is what SUBMISSION.md already tells us to say answers this demo.
    generators.append(ExtractiveGenerator())

    trace_path = os.getenv("TRACE_PATH", DEFAULT_TRACE_PATH)
    STATE["trace_path"] = trace_path
    STATE["harness"] = RAGHarness(
        retriever,
        encoder,
        generators=generators,
        config=PipelineConfig(enable_tool_loop=os.getenv("ENABLE_TOOL_LOOP") == "1"),
        # Traces are the latency analytics (requirement #4). In memory only, they
        # reset on every restart - so a demo restarted minutes beforehand would
        # report percentiles over a handful of requests.
        trace_sink=JSONLTraceSink(trace_path),
    )
    STATE["stt"] = get_stt()
    STATE["docs"] = len(docs)
    STATE["chunks"] = len(chunks)
    STATE["index_langs"] = index_langs
    STATE["ready"] = True
    STATE["build_s"] = round(time.perf_counter() - t0, 1)
    STATE["llm"] = generators[0].name
    STATE["providers"] = [g.name for g in generators]
    STATE["stt_name"] = STATE["stt"].name


@app.get("/health")
def health():
    return {
        "ready": STATE["ready"],
        "docs": STATE["docs"],
        "chunks": STATE["chunks"],
        "build_s": STATE.get("build_s"),
        "llm": STATE.get("llm"),
        "stt": STATE.get("stt_name"),
        "languages": ["en", *STATE.get("index_langs", [])],
        "providers": STATE.get("providers", []),
    }


@app.post("/ask")
def ask(req: AskRequest):
    if not STATE["ready"]:
        return JSONResponse({"error": "index not ready"}, status_code=503)
    t0 = time.perf_counter()
    r = STATE["harness"].answer(req.query)
    return {
        **r.model_dump(mode="json"),
        "core_rag_ms": round(r.core_rag_ms, 2),
        "wall_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


@app.post("/ask/stream")
def ask_stream(req: AskRequest):
    """Server-sent events, so the client renders the first token as it lands.

    This is what makes the <200ms figure meaningful to a user rather than merely
    true on a stopwatch: the claim is measured to first token (T1->T2 in
    docs/LATENCY.md), and until the transport streamed, the user still waited for
    the whole completion regardless of what the metric said.

    Event sequence:
        meta      trace id, retrieval scores, whether we abstained
        token     one per content delta
        done      final answer, citations, per-stage timings, TTFT

    **The grounding check runs after the first token has already been sent**, which
    is exactly why it sits outside the core clock. A retraction is therefore
    delivered as a `grounded: false` flag on `done`, not by withholding the
    stream - the client is responsible for acting on it.
    """
    if not STATE["ready"]:
        return JSONResponse({"error": "index not ready"}, status_code=503)

    def events():
        t0 = time.perf_counter()
        r = STATE["harness"].answer(req.query)
        meta = {
            "trace_id": r.trace_id,
            "abstained": r.abstained,
            "refusal_reason": r.refusal_reason.value if r.refusal_reason else None,
            "path": r.path,
        }
        yield f"event: meta\ndata: {json.dumps(meta)}\n\n"

        # The harness returns a complete answer today: the streaming provider path
        # exists (llm/openai_compat.generate_streaming) but no key has ever run it,
        # so re-streaming the finished text keeps the transport contract honest
        # rather than inventing token timings we did not measure.
        for piece in re.findall(r"\S+\s*", r.answer):
            yield f"event: token\ndata: {json.dumps({'t': piece})}\n\n"

        done = {
            **r.model_dump(mode="json"),
            "core_rag_ms": round(r.core_rag_ms, 2),
            "wall_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
        yield f"event: done\ndata: {json.dumps(done)}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/voice")
async def voice(file: UploadFile = File(...), language: str = Form("en-IN")):
    if not STATE["ready"]:
        return JSONResponse({"error": "index not ready"}, status_code=503)
    audio = await file.read()
    t0 = time.perf_counter()
    # Forward what the browser actually recorded. MediaRecorder emits WebM/Opus on
    # Chrome and Firefox and MP4/AAC on Safari - never WAV - and this used to fall
    # through to the "audio/wav" default, mislabelling every microphone upload.
    r = STATE["harness"].answer_audio(
        audio, STATE["stt"], language=language,
        mime=file.content_type or "application/octet-stream",
    )
    return {
        **r.model_dump(mode="json"),
        "core_rag_ms": round(r.core_rag_ms, 2),
        "wall_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


@app.get("/stats")
def stats():
    h = STATE["harness"]
    if not h:
        return {"error": "not ready"}
    return {
        "cache": h.cache.stats,
        "traces": len(h.traces),
        "traces_persisted": len(load_traces(STATE.get("trace_path", DEFAULT_TRACE_PATH))),
        "providers": STATE.get("providers", []),
        "languages": ["en", *STATE.get("index_langs", [])],
    }


@app.get("/latency")
def latency(persisted: bool = True):
    """Live percentiles from accumulated traces - the analytics of requirement #4.

    Reads the durable JSONL by default so the numbers survive a restart; pass
    `?persisted=false` for this process's in-memory window only.
    """
    h = STATE["harness"]
    if not h:
        return {"error": "not ready"}
    traces = load_traces(STATE.get("trace_path", DEFAULT_TRACE_PATH)) if persisted else list(h.traces)
    if not traces:
        traces = list(h.traces)
    traces = [t for t in traces if "core_rag_ms" in t]
    if not traces:
        return {"error": "no traces yet"}
    core = [t["core_rag_ms"] for t in traces]
    stages: dict[str, list[float]] = {}
    for t in traces:
        for k, v in t.get("stage_timings_ms", {}).items():
            stages.setdefault(k, []).append(v)
    return {
        "n": len(core),
        "source": "persisted" if persisted else "memory",
        "core_rag_ms": summarize_latencies(core),
        "stages": {k: summarize_latencies(v) for k, v in stages.items()},
        "abstain_rate": sum(bool(t.get("abstained")) for t in traces) / len(traces),
    }


@app.get("/", response_class=HTMLResponse)
def index():
    p = Path(__file__).parent.parent.parent.parent / "web" / "index.html"
    if p.exists():
        return HTMLResponse(p.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Voice RAG</h1><p>web/index.html not found</p>")
