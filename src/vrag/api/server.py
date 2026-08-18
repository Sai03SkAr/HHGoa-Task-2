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

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from vrag.bench.metrics import summarize_latencies
from vrag.chunking.strategies import CrossLingualChunking, PassageNativeChunking
from vrag.data.ingest import load_corpus
from vrag.embed.encoder import get_encoder
from vrag.harness.orchestrator import PipelineConfig, RAGHarness
from vrag.index.hybrid import HybridRetriever
from vrag.llm.groq import GroqGenerator, MockGenerator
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
    docs, _ = load_corpus(os.getenv("CORPUS_DIR", "data/corpus"))
    docs = docs[:max_docs]

    encoder = get_encoder(os.getenv("ENCODER", "fastembed"))
    if hasattr(encoder, "warmup"):
        encoder.warmup()  # pay the model-load cost before the first user query

    chunks = CrossLingualChunking(PassageNativeChunking()).chunk_corpus(docs)
    retriever = HybridRetriever.build(chunks, encoder)

    generators = []
    groq = GroqGenerator()
    if groq.available:
        generators.append(groq)
    generators.append(MockGenerator())  # keyless fallback so the demo always answers

    STATE["harness"] = RAGHarness(retriever, encoder, generators=generators, config=PipelineConfig())
    STATE["stt"] = get_stt()
    STATE["docs"] = len(docs)
    STATE["chunks"] = len(chunks)
    STATE["ready"] = True
    STATE["build_s"] = round(time.perf_counter() - t0, 1)
    STATE["llm"] = generators[0].name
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


@app.post("/voice")
async def voice(file: UploadFile = File(...), language: str = Form("en-IN")):
    if not STATE["ready"]:
        return JSONResponse({"error": "index not ready"}, status_code=503)
    audio = await file.read()
    t0 = time.perf_counter()
    r = STATE["harness"].answer_audio(audio, STATE["stt"], language=language)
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
    return {"cache": h.cache.stats, "traces": len(h.traces)}


@app.get("/latency")
def latency():
    """Live percentiles from accumulated traces - the analytics of requirement #4."""
    h = STATE["harness"]
    if not h or not h.traces:
        return {"error": "no traces yet"}
    core = [t["core_rag_ms"] for t in h.traces]
    stages: dict[str, list[float]] = {}
    for t in h.traces:
        for k, v in t["stage_timings_ms"].items():
            stages.setdefault(k, []).append(v)
    return {
        "n": len(core),
        "core_rag_ms": summarize_latencies(core),
        "stages": {k: summarize_latencies(v) for k, v in stages.items()},
        "abstain_rate": sum(t["abstained"] for t in h.traces) / len(h.traces),
    }


@app.get("/", response_class=HTMLResponse)
def index():
    p = Path(__file__).parent.parent.parent.parent / "web" / "index.html"
    if p.exists():
        return HTMLResponse(p.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Voice RAG</h1><p>web/index.html not found</p>")
