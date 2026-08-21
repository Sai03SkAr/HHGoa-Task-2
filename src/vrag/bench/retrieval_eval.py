"""The chunking bake-off (requirement #2).

Scores every chunking strategy against MSMARCO-XI's `is_selected` relevance labels
so the shipped configuration is chosen by evidence, not by taste.

    python -m vrag.bench.retrieval_eval --queries 300 --encoder fastembed
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from vrag.bench.metrics import hit_at_k, ndcg_at_k, recall_at_k, reciprocal_rank, summarize_latencies
from vrag.chunking.base import ChunkingStrategy, Document
from vrag.chunking.strategies import (
    ContextualChunking,
    CrossLingualChunking,
    FixedSizeChunking,
    PassageNativeChunking,
    PropositionChunking,
    SemanticChunking,
    SentenceWindowChunking,
)
from vrag.data.ingest import EvalQuery, load_corpus
from vrag.embed.encoder import get_encoder
from vrag.index.hybrid import HybridRetriever


def base_doc_id(doc_id: str) -> str:
    """Cross-lingual twins carry a '~hi' suffix; relevance is judged on the parent."""
    return doc_id.split("~", 1)[0]


def build_strategies(encoder, aligned_langs: list[str] | None = None) -> dict[str, ChunkingStrategy]:
    """The strategy matrix. Decorators compose over bases rather than duplicating them."""
    aligned_langs = aligned_langs or ["hi"]
    return {
        "passage_native": PassageNativeChunking(),
        "fixed_256_64": FixedSizeChunking(size=256, overlap=64),
        "fixed_128_32": FixedSizeChunking(size=128, overlap=32),
        "sentence_window_2": SentenceWindowChunking(window=2),
        "semantic_p25": SemanticChunking(encoder.encode, percentile=25.0),
        "proposition": PropositionChunking(min_words=5),
        "contextual_passage": ContextualChunking(PassageNativeChunking()),
        "contextual_sentwin": ContextualChunking(SentenceWindowChunking(window=2)),
        "crosslingual_passage": CrossLingualChunking(
            PassageNativeChunking(), aligned_langs=aligned_langs
        ),
        # The bake-off winners optimize different languages: contextual wins
        # English, cross-lingual wins Hindi. Because both are decorators, the
        # combination is a composition rather than a tenth implementation.
        "contextual_crosslingual": ContextualChunking(
            CrossLingualChunking(PassageNativeChunking(), aligned_langs=aligned_langs)
        ),
        # Decorator ORDER matters. Outer-contextual computes one English header
        # and prepends it to the Hindi text too, diluting the Hindi embedding.
        # Outer-crosslingual applies contextual to each language's own document,
        # so each chunk gets a header in its own language.
        "crosslingual_contextual": CrossLingualChunking(
            ContextualChunking(PassageNativeChunking()), aligned_langs=aligned_langs
        ),
    }


def build_once(name, strategy, docs, encoder, mode):
    """Chunk + index a strategy once; reused across query languages.

    Indexing dominates runtime, and the index does not depend on the query
    language, so rebuilding per language would double the whole job for nothing.
    """
    t0 = time.perf_counter()
    chunks = strategy.chunk_corpus(docs)
    chunk_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    retriever = HybridRetriever.build(
        chunks,
        encoder,
        use_dense=mode in ("hybrid", "dense"),
        use_lexical=mode in ("hybrid", "lexical"),
    )
    build_ms = (time.perf_counter() - t0) * 1000
    return retriever, len(chunks), chunk_ms, build_ms


def evaluate_strategy(
    name: str,
    strategy: ChunkingStrategy,
    docs: list[Document],
    queries: list[EvalQuery],
    encoder,
    k: int = 5,
    use_hindi_queries: bool = False,
    mode: str = "hybrid",
    prebuilt=None,
    lang: str | None = None,
) -> dict:
    # `use_hindi_queries` predates B6's multi-language support; `lang` supersedes it
    # and wins when both are given.
    lang = lang or ("hi" if use_hindi_queries else "en")
    if prebuilt is None:
        retriever, n_chunks, chunk_ms, build_ms = build_once(name, strategy, docs, encoder, mode)
    else:
        retriever, n_chunks, chunk_ms, build_ms = prebuilt

    r1 = r5 = r20 = mrr = ndcg = hit5 = 0.0
    latencies: list[float] = []
    for q in queries:
        query_text = q.query_in(lang)
        if not query_text:
            continue
        relevant = set(q.relevant_doc_ids)
        t0 = time.perf_counter()
        res = retriever.retrieve(query_text, k=20, candidate_k=50)
        latencies.append((time.perf_counter() - t0) * 1000)
        # Chunk -> doc mapping, deduped, order preserved.
        seen: set[str] = set()
        doc_ids: list[str] = []
        for c in res.chunks:
            d = base_doc_id(c.chunk.doc_id)
            if d not in seen:
                seen.add(d)
                doc_ids.append(d)
        r1 += recall_at_k(doc_ids, relevant, 1)
        r5 += recall_at_k(doc_ids, relevant, 5)
        r20 += recall_at_k(doc_ids, relevant, 20)
        hit5 += hit_at_k(doc_ids, relevant, 5)
        mrr += reciprocal_rank(doc_ids, relevant, 10)
        ndcg += ndcg_at_k(doc_ids, relevant, 10)

    n = max(len([q for q in queries if q.query_in(lang)]), 1)
    lat = summarize_latencies(latencies)
    return {
        "strategy": name,
        "mode": mode,
        "lang": lang,
        "n_chunks": n_chunks,
        "recall@1": r1 / n,
        "recall@5": r5 / n,
        "recall@20": r20 / n,
        "hit@5": hit5 / n,
        "mrr@10": mrr / n,
        "ndcg@10": ndcg / n,
        "chunk_ms": chunk_ms,
        "index_build_ms": build_ms,
        "query_p50_ms": lat["p50"],
        "query_p100_ms": lat["p100"],
        "n_queries": n,
    }


def format_table(rows: list[dict]) -> str:
    hdr = (
        f"| {'strategy':22s} | {'lang':4s} | {'mode':8s} | {'chunks':>7s} | "
        f"{'R@1':>6s} | {'R@5':>6s} | {'R@20':>6s} | {'MRR@10':>6s} | {'nDCG@10':>7s} | "
        f"{'p50 ms':>7s} | {'p100 ms':>7s} |"
    )
    sep = "|" + "|".join("-" * len(c) for c in hdr.split("|")[1:-1]) + "|"
    lines = [hdr, sep]
    for r in rows:
        lines.append(
            f"| {r['strategy']:22s} | {r['lang']:4s} | {r['mode']:8s} | {r['n_chunks']:7d} | "
            f"{r['recall@1']:6.3f} | {r['recall@5']:6.3f} | {r['recall@20']:6.3f} | "
            f"{r['mrr@10']:6.3f} | {r['ndcg@10']:7.3f} | "
            f"{r['query_p50_ms']:7.2f} | {r['query_p100_ms']:7.2f} |"
        )
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=int, default=300)
    ap.add_argument("--docs", type=int, default=0, help="0 = all")
    ap.add_argument("--encoder", default="fastembed", choices=["fastembed", "hashing"])
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--out", default="bench_results/retrieval.json")
    ap.add_argument("--modes", default="hybrid")
    ap.add_argument("--hindi", action="store_true", help="shorthand for --langs en,hi")
    ap.add_argument("--langs", default="",
                    help="comma-separated query languages to evaluate, e.g. en,hi,ta (B6)")
    ap.add_argument("--index-langs", default="",
                    help="aligned languages the cross-lingual strategies index "
                         "(default: every non-English query language)")
    ap.add_argument("--only", default="", help="comma-separated strategy subset")
    a = ap.parse_args()

    langs = [s.strip() for s in a.langs.split(",") if s.strip()] or (
        ["en", "hi"] if a.hindi else ["en"]
    )
    index_langs = [s.strip() for s in a.index_langs.split(",") if s.strip()] or (
        [l for l in langs if l != "en"] or ["hi"]
    )

    docs, queries = load_corpus(a.corpus)
    if a.docs:
        docs = docs[: a.docs]
        keep = {d.doc_id for d in docs}
        queries = [q for q in queries if set(q.relevant_doc_ids) & keep]
    queries = queries[: a.queries]
    print(
        f"corpus: {len(docs)} docs | eval queries: {len(queries)} | encoder={a.encoder} | "
        f"query langs={','.join(langs)} | indexed={','.join(['en', *index_langs])}"
    )
    for lg in langs:
        have = sum(1 for q in queries if q.query_in(lg))
        if have < len(queries):
            print(f"  ! only {have}/{len(queries)} queries have a {lg} phrasing "
                  f"- rebuild the corpus with --extra-langs {lg}")

    encoder = get_encoder(a.encoder) if a.encoder == "fastembed" else get_encoder("hashing", dim=256)
    if hasattr(encoder, "warmup"):
        print("warming encoder...")
        encoder.warmup()

    strategies = build_strategies(encoder, aligned_langs=index_langs)
    if a.only:
        want = {s.strip() for s in a.only.split(",")}
        strategies = {k: v for k, v in strategies.items() if k in want}

    rows: list[dict] = []
    for mode in [m.strip() for m in a.modes.split(",")]:
        for name, strat in strategies.items():
            t0 = time.perf_counter()
            prebuilt = build_once(name, strat, docs, encoder, mode)
            print(f"  [{name}] indexed {prebuilt[1]} chunks in {time.perf_counter()-t0:.0f}s", flush=True)
            for lg in langs:
                t1 = time.perf_counter()
                r = evaluate_strategy(
                    name, strat, docs, queries, encoder,
                    lang=lg, mode=mode, prebuilt=prebuilt,
                )
                rows.append(r)
                print(
                    f"  {name:22s} {r['lang']} {mode:8s} chunks={r['n_chunks']:6d} "
                    f"R@5={r['recall@5']:.3f} MRR={r['mrr@10']:.3f} nDCG={r['ndcg@10']:.3f} "
                    f"p50={r['query_p50_ms']:.1f}ms  ({time.perf_counter()-t1:.0f}s)",
                    flush=True,
                )

    rows.sort(key=lambda r: -r["ndcg@10"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=2))
    print("\n" + format_table(rows))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
