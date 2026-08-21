"""Measure peak resident memory of a built index, as a function of MAX_DOCS.

**Why this exists.** A5 (deployment) is blocked: Fly.io and Hugging Face Spaces
both require a payment method for a container that can run this service. Koyeb's
free tier does not require a card, but caps an instance at **512 MB RAM**, and
`fly.toml` documents this app's floor as 2 GB. Whether a reduced corpus actually
fits in 512 MB was recorded in PERSON_A_HANDOFF.md as "genuinely unknown, not
confirmed-impossible" - so it is a measurement, not an argument.

What is measured is peak RSS of the whole process after the index is built and a
query has been served: the Python interpreter, the ONNX runtime and its weights,
the HNSW graph, the BM25 postings, and the retained chunk texts. That is the
number the platform enforces, as opposed to any single component's share of it.

Usage:
    PYTHONPATH=src python scripts/measure_memory.py 250 500 1000 2000

Each size runs in a **fresh subprocess**. Measuring them in one process would
charge every size for the peak of the largest one before it, since neither the
allocator nor the ONNX runtime returns freed pages to the OS promptly.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Run inside the child. Kept as source text so the parent stays dependency-free.
CHILD = r"""
import json, os, resource, sys, time
sys.path.insert(0, "src")

from vrag.chunking.strategies import CrossLingualChunking, PassageNativeChunking
from vrag.data.ingest import load_corpus
from vrag.embed.encoder import get_encoder
from vrag.harness.orchestrator import RAGHarness
from vrag.index.hybrid import HybridRetriever
from vrag.llm.groq import MockGenerator

max_docs = int(sys.argv[1])
index_langs = [s for s in os.environ.get("INDEX_LANGS", "hi,ta").split(",") if s]

t0 = time.perf_counter()
# Mirror server.build_state exactly, including the streaming load. Set
# VRAG_EAGER_CORPUS=1 to reproduce the old load-everything-then-slice path,
# which is how the ~1.5GB flat-in-corpus-size baseline was measured.
if os.environ.get("VRAG_EAGER_CORPUS") == "1":
    docs, _ = load_corpus(os.environ.get("CORPUS_DIR", "data/corpus"))
    docs = docs[:max_docs]
else:
    docs, _ = load_corpus(
        os.environ.get("CORPUS_DIR", "data/corpus"),
        max_docs=max_docs, load_queries=False,
    )
enc = get_encoder("fastembed")
enc.warmup()
chunks = CrossLingualChunking(PassageNativeChunking(), aligned_langs=index_langs).chunk_corpus(docs)
retriever = HybridRetriever.build(chunks, enc)
harness = RAGHarness(retriever, enc, generators=[MockGenerator()])
build_s = time.perf_counter() - t0

# Serve real queries: the encoder allocates its inference arenas lazily, so a
# built-but-never-queried index understates steady-state RSS.
for q in ("what is a corporation", "निगम क्या है", "நிறுவனம் என்றால் என்ன"):
    harness.answer(q)

peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
# Linux reports ru_maxrss in KiB, macOS in bytes.
peak_mb = peak_kb / 1024 / 1024 if sys.platform == "darwin" else peak_kb / 1024

print("RESULT " + json.dumps({
    "max_docs": max_docs,
    "docs": len(docs),
    "chunks": len(chunks),
    "peak_rss_mb": round(peak_mb, 1),
    "build_s": round(build_s, 1),
}))
"""

KOYEB_LIMIT_MB = 512


def main() -> int:
    sizes = [int(a) for a in sys.argv[1:]] or [250, 500, 1000, 2000]
    rows = []
    for size in sizes:
        print(f"--- MAX_DOCS={size} ---", flush=True)
        proc = subprocess.run(
            [sys.executable, "-c", CHILD, str(size)],
            cwd=ROOT, capture_output=True, text=True,
        )
        line = next(
            (ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")), None
        )
        if line is None:
            print(f"  FAILED\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
            continue
        row = json.loads(line[len("RESULT "):])
        rows.append(row)
        headroom = KOYEB_LIMIT_MB - row["peak_rss_mb"]
        verdict = "fits" if headroom > 0 else "OVER"
        print(
            f"  {row['docs']:>5} docs -> {row['chunks']:>6} chunks | "
            f"peak RSS {row['peak_rss_mb']:>6.1f} MB | build {row['build_s']:>5.1f}s | "
            f"{verdict} 512MB (headroom {headroom:+.1f} MB)",
            flush=True,
        )

    out = ROOT / "bench_results" / "memory.json"
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")

    # The platform kills the container at the cap; it does not degrade. So the
    # usable size is the largest one leaving real headroom for request-time
    # allocation, not the largest one that merely completed a build.
    safe = [r for r in rows if r["peak_rss_mb"] < KOYEB_LIMIT_MB * 0.8]
    if safe:
        best = max(safe, key=lambda r: r["docs"])
        print(f"Largest size under 80% of 512MB: MAX_DOCS={best['max_docs']} "
              f"({best['peak_rss_mb']} MB)")
    else:
        print("No tested size fits 512MB with headroom - Koyeb free tier is not viable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
