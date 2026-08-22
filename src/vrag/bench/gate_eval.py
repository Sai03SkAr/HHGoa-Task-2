"""Does the abstention threshold carry relevance information — per language?

`bench_results/MULTILINGUAL.md` §2 left an open question that the guardrail
benchmark structurally cannot answer. Tamil scored a **0.0% false-abstention
rate**, the best number in the table, alongside an **R@5 of 0.299**, the worst.
Those two results are in tension: a gate that almost never refuses, attached to
retrieval that finds the right passage under a third of the time, is not
necessarily a good gate. It may simply be a gate that cannot tell the two cases
apart, in which case Tamil users get **confident wrong answers instead of
refusals** — the precise failure requirement #6 asks us to prevent.

The guardrail eval cannot settle this because it scores adversarial inputs
(injection, unsafe, out-of-corpus, nonsense), which are easy: they are unrelated
to the corpus in any language. The hard case is a **legitimate in-corpus question
whose answer retrieval failed to find**. Should the system answer from the wrong
passage, or say it does not know? The gate's only input is `top_dense_score`, so
the question reduces to a measurable one:

    Does top_dense_score separate queries where retrieval SUCCEEDED
    from queries where it FAILED — and does it separate them per language?

This module measures that directly. For every labelled query it records the
top-1 cosine the gate would threshold, and labels the query a **hit** (a relevant
document is in the top-5) or a **miss**. It then reports how well that score
ranks hits above misses.

**AUC is the headline.** It is the probability that a randomly chosen hit scores
above a randomly chosen miss:

    1.0  perfect separation - the threshold is a true confidence signal
    0.5  no separation at all - the score is noise, and any threshold
         chosen on it is arbitrary regardless of the F1 it produces

AUC is used rather than a threshold-specific rate because it is invariant to
where the threshold sits. A bad threshold on a discriminative score is a tuning
problem; a well-tuned threshold on a non-discriminative score is unfixable by
tuning, and that distinction is the entire point of this measurement.

Usage:
    PYTHONPATH=src python -m vrag.bench.gate_eval --queries 200 --docs 4000 \
        --langs en,hi,ta --index-langs hi,ta
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from vrag.bench.metrics import hit_at_k
from vrag.bench.retrieval_eval import base_doc_id
from vrag.chunking.strategies import CrossLingualChunking, PassageNativeChunking
from vrag.data.ingest import load_corpus
from vrag.embed.encoder import get_encoder
from vrag.guardrails.retrieval_gate import (
    anchor_threshold_for,
    detect_script,
    threshold_for,
)
from vrag.index.hybrid import HybridRetriever


def auc(hits: list[float], misses: list[float]) -> float:
    """Probability a random hit outscores a random miss (Mann-Whitney U / mn).

    Ties count as half, which is the standard convention and matters here: a
    degenerate scorer returning one constant value for everything must come out
    at exactly 0.5, not 0.0 or 1.0.
    """
    if not hits or not misses:
        return float("nan")
    wins = 0.0
    for h in hits:
        for m in misses:
            wins += 1.0 if h > m else 0.5 if h == m else 0.0
    return wins / (len(hits) * len(misses))


def quantiles(xs: list[float]) -> dict[str, float]:
    if not xs:
        return {"n": 0}
    s = sorted(xs)

    def q(p: float) -> float:
        return s[min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))]

    return {
        "n": len(s),
        "min": round(s[0], 4),
        "p25": round(q(0.25), 4),
        "median": round(q(0.50), 4),
        "p75": round(q(0.75), 4),
        "max": round(s[-1], 4),
        "mean": round(sum(s) / len(s), 4),
    }


def evaluate_language(retriever, queries, lang: str, k: int = 5) -> dict:
    """Split top-1 cosine by whether retrieval actually found a relevant doc."""
    hit_scores: list[float] = []
    miss_scores: list[float] = []
    # The gate has a second, currently-disabled signal: MIN_DENSE_MARGIN, the gap
    # between the best and second-best cosine. It is scored alongside the
    # absolute score because the two can fail independently - a flat top-k
    # distribution is the signature of "nothing here stands out" even when
    # absolute similarity is high, which is exactly Tamil's failure mode.
    hit_margins: list[float] = []
    miss_margins: list[float] = []
    # Third candidate: the best cosine against ANCHOR-language (English) chunks
    # only. `score` above is measured against whichever language matched best,
    # which for a Tamil query is an aligned Tamil passage - a same-language
    # comparison that scores high on surface similarity regardless of relevance.
    # The anchor comparison keeps the cross-lingual gap that leaves room for
    # relevance to show up in the number. See guardrails/retrieval_gate.py.
    hit_anchor: list[float] = []
    miss_anchor: list[float] = []
    would_abstain_on_hit = would_abstain_on_miss = 0
    anchor_abstain_on_hit = anchor_abstain_on_miss = 0
    threshold = None
    anchor_thr = None

    for q in queries:
        text = q.query_in(lang)
        if not text:
            continue
        res = retriever.retrieve(text, k=20, candidate_k=50)
        seen: set[str] = set()
        doc_ids: list[str] = []
        for c in res.chunks:
            d = base_doc_id(c.chunk.doc_id)
            if d not in seen:
                seen.add(d)
                doc_ids.append(d)

        score = res.top_dense_score
        margin = res.dense_margin
        anchor = res.anchor_dense_score
        threshold = threshold_for(text)
        anchor_thr = anchor_threshold_for(text)
        is_hit = hit_at_k(doc_ids, set(q.relevant_doc_ids), k) > 0
        if is_hit:
            hit_scores.append(score)
            hit_margins.append(margin)
            would_abstain_on_hit += score < threshold
            if anchor is not None:
                hit_anchor.append(anchor)
                anchor_abstain_on_hit += anchor < anchor_thr
        else:
            miss_scores.append(score)
            miss_margins.append(margin)
            would_abstain_on_miss += score < threshold
            if anchor is not None:
                miss_anchor.append(anchor)
                anchor_abstain_on_miss += anchor < anchor_thr

    n_hit, n_miss = len(hit_scores), len(miss_scores)
    return {
        "lang": lang,
        "script": detect_script(queries[0].query_in(lang)) if queries else "?",
        "threshold": threshold,
        "n_hit": n_hit,
        "n_miss": n_miss,
        "hit_rate@5": round(n_hit / max(n_hit + n_miss, 1), 4),
        "auc": round(auc(hit_scores, miss_scores), 4),
        "hit_scores": quantiles(hit_scores),
        "miss_scores": quantiles(miss_scores),
        # Same question asked of the margin signal. If this AUC is materially
        # better than `auc` for a language, enabling MIN_DENSE_MARGIN for that
        # script is a cheap real fix; if it is also ~0.5, the gate has no usable
        # signal at all and only a new one (answerability, better encoder) helps.
        "auc_margin": round(auc(hit_margins, miss_margins), 4),
        "hit_margins": quantiles(hit_margins),
        "miss_margins": quantiles(miss_margins),
        # What the shipped threshold does with each population. The second is the
        # number that matters: a miss the gate does NOT catch becomes a confident
        # wrong answer.
        "abstain_on_hit_rate": round(would_abstain_on_hit / max(n_hit, 1), 4),
        "abstain_on_miss_rate": round(would_abstain_on_miss / max(n_miss, 1), 4),
        # The anchor-language candidate, scored identically so the two are
        # directly comparable. `auc_anchor` is the headline: if it beats `auc`
        # for a language, the gate has a usable signal it was not reading.
        "anchor_threshold": anchor_thr,
        "auc_anchor": round(auc(hit_anchor, miss_anchor), 4),
        "hit_anchor": quantiles(hit_anchor),
        "miss_anchor": quantiles(miss_anchor),
        "anchor_abstain_on_hit_rate": round(anchor_abstain_on_hit / max(n_hit, 1), 4),
        "anchor_abstain_on_miss_rate": round(anchor_abstain_on_miss / max(n_miss, 1), 4),
    }


def verdict(auc_value: float) -> str:
    if auc_value != auc_value:  # NaN
        return "n/a (one class empty)"
    if auc_value >= 0.75:
        return "discriminative"
    if auc_value >= 0.65:
        return "weak"
    if auc_value >= 0.55:
        return "very weak"
    return "none - threshold is arbitrary"


def format_table(rows: list[dict]) -> str:
    hdr = (
        f"| {'lang':4s} | {'thr':>5s} | {'hit@5':>6s} | {'AUC score':>9s} | "
        f"{'AUC margin':>10s} | {'AUC anchor':>10s} | {'verdict (anchor)':22s} | "
        f"{'hit med':>7s} | {'miss med':>8s} | {'gap':>6s} | "
        f"{'abstain|hit':>11s} | {'abstain|miss':>12s} | "
        f"{'anch ab|hit':>11s} | {'anch ab|miss':>12s} |"
    )
    sep = "|" + "|".join("-" * len(c) for c in hdr.split("|")[1:-1]) + "|"
    lines = [hdr, sep]
    for r in rows:
        hm = r["hit_scores"].get("median", float("nan"))
        mm = r["miss_scores"].get("median", float("nan"))
        lines.append(
            f"| {r['lang']:4s} | {r['threshold']:5.2f} | {r['hit_rate@5']:6.3f} | "
            f"{r['auc']:9.3f} | {r['auc_margin']:10.3f} | {r['auc_anchor']:10.3f} | "
            f"{verdict(r['auc_anchor']):22s} | "
            f"{hm:7.3f} | {mm:8.3f} | "
            f"{hm - mm:6.3f} | {r['abstain_on_hit_rate']:11.3f} | "
            f"{r['abstain_on_miss_rate']:12.3f} | "
            f"{r['anchor_abstain_on_hit_rate']:11.3f} | "
            f"{r['anchor_abstain_on_miss_rate']:12.3f} |"
        )
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--docs", type=int, default=4000)
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--langs", default="en,hi,ta")
    ap.add_argument("--index-langs", default="hi,ta")
    ap.add_argument("--encoder", default="fastembed")
    ap.add_argument("--out", default="bench_results/gate_discrimination.json")
    a = ap.parse_args()

    langs = [s.strip() for s in a.langs.split(",") if s.strip()]
    index_langs = [s.strip() for s in a.index_langs.split(",") if s.strip()]

    docs, queries = load_corpus(a.corpus, max_docs=a.docs or None)
    keep = {d.doc_id for d in docs}
    queries = [q for q in queries if set(q.relevant_doc_ids) & keep][: a.queries]
    print(f"corpus: {len(docs)} docs | queries: {len(queries)} | "
          f"indexed: en,{','.join(index_langs)}", flush=True)

    encoder = get_encoder(a.encoder)
    if hasattr(encoder, "warmup"):
        print("warming encoder...", flush=True)
        encoder.warmup()

    t0 = time.perf_counter()
    chunks = CrossLingualChunking(
        PassageNativeChunking(), aligned_langs=index_langs
    ).chunk_corpus(docs)
    retriever = HybridRetriever.build(chunks, encoder)
    print(f"indexed {len(chunks)} chunks in {time.perf_counter() - t0:.0f}s", flush=True)

    rows = []
    for lang in langs:
        t1 = time.perf_counter()
        row = evaluate_language(retriever, queries, lang)
        row["eval_s"] = round(time.perf_counter() - t1, 1)
        rows.append(row)
        print(f"  [{lang}] AUC(score)={row['auc']:.3f} AUC(margin)={row['auc_margin']:.3f} "
              f"AUC(anchor)={row['auc_anchor']:.3f} hit@5={row['hit_rate@5']:.3f}", flush=True)

    print("\n" + format_table(rows))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "config": {"docs": len(docs), "queries": len(queries),
                   "index_langs": index_langs, "encoder": a.encoder},
        "rows": rows,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
