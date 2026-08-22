"""Latency analytics (requirements #3 and #4).

Reports P50/P70/P100 per stage and for each of the three clocks defined in
docs/LATENCY.md. Deliberately reports P100 (the true max, not p99) because the
brief asked for it and because it is where degradation actually shows.

Runs cold and warm passes separately: a warm-cache number alone would be a
"lucky run", which the brief explicitly rules out.

    python -m vrag.bench.latency --queries 200
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from vrag.bench.metrics import summarize_latencies
from vrag.chunking.strategies import CrossLingualChunking, PassageNativeChunking
from vrag.data.ingest import load_corpus
from vrag.embed.encoder import get_encoder
from vrag.harness.orchestrator import PipelineConfig, RAGHarness
from vrag.index.hybrid import HybridRetriever
from vrag.llm.base import ExtractiveGenerator
from vrag.llm.groq import GroqGenerator

STAGES = [
    "input_gate", "embed", "cache_lookup", "retrieve",
    "retrieval_gate", "generate", "grounding_check",
]


def build_harness(docs, encoder, strategy_name="crosslingual_passage", use_real_llm=False):
    # Shipped default, chosen by the bake-off: best Hindi retrieval (nDCG 0.482)
    # and within 1% of the best English score. See bench_results/RETRIEVAL.md.
    strategy = (
        CrossLingualChunking(PassageNativeChunking())
        if strategy_name == "crosslingual_passage"
        else PassageNativeChunking()
    )
    chunks = strategy.chunk_corpus(docs)
    retriever = HybridRetriever.build(chunks, encoder)
    gens = []
    if use_real_llm:
        g = GroqGenerator()
        if g.available:
            gens.append(g)
    if not gens:
        # Extractive, not Mock - the keyless tier the service actually ships.
        gens = [ExtractiveGenerator()]
    return RAGHarness(retriever, encoder, generators=gens, config=PipelineConfig())


def run(harness, queries, warm: bool) -> dict:
    if not warm:
        harness.cache.clear()
    per_stage: dict[str, list[float]] = {s: [] for s in STAGES}
    core: list[float] = []
    total: list[float] = []
    abstained = 0
    paths: dict[str, int] = {}

    for q in queries:
        t0 = time.perf_counter()
        r = harness.answer(q)
        total.append((time.perf_counter() - t0) * 1000)
        core.append(r.core_rag_ms)
        abstained += int(r.abstained)
        paths[r.path] = paths.get(r.path, 0) + 1
        for s in STAGES:
            if s in r.stage_timings_ms:
                per_stage[s].append(r.stage_timings_ms[s])

    return {
        "warm": warm,
        "n": len(queries),
        "abstain_rate": abstained / max(len(queries), 1),
        "paths": paths,
        "core_rag_ms": summarize_latencies(core),
        "end_to_end_text_ms": summarize_latencies(total),
        "stages": {s: summarize_latencies(v) for s, v in per_stage.items() if v},
    }


def fmt_row(label: str, s: dict) -> str:
    return (
        f"| {label:22s} | {s['p50']:8.2f} | {s['p70']:8.2f} | {s['p90']:8.2f} | "
        f"{s['p100']:9.2f} | {s['mean']:8.2f} | {s['n']:5d} |"
    )


def fmt_table(title: str, res: dict) -> str:
    lines = [
        f"### {title}",
        "",
        f"| {'stage':22s} | {'P50 ms':>8s} | {'P70 ms':>8s} | {'P90 ms':>8s} | {'P100 ms':>9s} | {'mean':>8s} | {'n':>5s} |",
        "|" + "|".join(["-" * 24, "-" * 10, "-" * 10, "-" * 10, "-" * 11, "-" * 10, "-" * 7]) + "|",
    ]
    for s, v in res["stages"].items():
        lines.append(fmt_row(s, v))
    lines.append(fmt_row("**CORE RAG (T1->T2)**", res["core_rag_ms"]))
    lines.append(fmt_row("end-to-end (text in)", res["end_to_end_text_ms"]))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--docs", type=int, default=4000)
    ap.add_argument("--encoder", default="fastembed")
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--out", default="bench_results/latency.json")
    ap.add_argument("--real-llm", action="store_true")
    ap.add_argument("--hindi", action="store_true")
    a = ap.parse_args()

    docs, eval_qs = load_corpus(a.corpus)
    docs = docs[: a.docs]
    keep = {d.doc_id for d in docs}
    eval_qs = [q for q in eval_qs if set(q.relevant_doc_ids) & keep][: a.queries]
    queries = [(q.query_hi if a.hindi else q.query_en) for q in eval_qs]
    queries = [q for q in queries if q]

    encoder = get_encoder(a.encoder) if a.encoder == "fastembed" else get_encoder("hashing", dim=256)
    if hasattr(encoder, "warmup"):
        print("warming encoder (excluded from measurements)...")
        encoder.warmup()

    print(f"building index over {len(docs)} docs...")
    t0 = time.perf_counter()
    harness = build_harness(docs, encoder, use_real_llm=a.real_llm)
    print(f"index built in {time.perf_counter()-t0:.0f}s | {len(queries)} queries")

    cold = run(harness, queries, warm=False)
    warm = run(harness, queries, warm=True)

    out = {
        "cold": cold,
        "warm": warm,
        "config": {
            "docs": len(docs), "queries": len(queries), "encoder": a.encoder,
            "real_llm": a.real_llm, "lang": "hi" if a.hindi else "en",
        },
        "cache_stats": harness.cache.stats,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))

    print("\n" + fmt_table("Cold cache", cold))
    print("\n" + fmt_table("Warm cache", warm))
    print(f"\ncore RAG P50={cold['core_rag_ms']['p50']:.1f}ms "
          f"P70={cold['core_rag_ms']['p70']:.1f}ms "
          f"P100={cold['core_rag_ms']['p100']:.1f}ms")
    print(f"abstain rate: cold={cold['abstain_rate']:.1%}  paths={cold['paths']}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
