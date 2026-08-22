"""Answer-quality evaluation (C5) — the dimension nothing else measures.

Retrieval has Recall/MRR/nDCG, latency has P50/P70/P100, guardrails have
precision/recall. Whether the final answer is any *good* was never scored.

MSMARCO-XI hands us gold answers for free (`Answer` / `Eng_Answer`), so this uses
the standard MS MARCO metrics - token-level F1 and exact match - plus two things
specific to a RAG system: whether citations point at chunks that exist, and how
often the grounding guardrail fires.

    PYTHONPATH=src python -m vrag.bench.answer_eval --queries 200 --langs en,hi,ta

A caveat that matters more than any number below
------------------------------------------------
With no LLM key every answer comes from the extractive path (bug #13: the fast
path now routes on cosine, so the sub-threshold band falls through to the same
extractive tier rather than to a mock),
and **both copy context verbatim**. So:

  * token-F1 measures how well sentence *selection* matches the gold answer -
    a real and useful signal about retrieval plus extraction;
  * grounding rate is near-vacuous - text copied from the context is grounded by
    construction, so a 0% hallucination rate here says nothing about a real model.

Run with --real-llm once a key exists; that is the number requirement #6's
"hallucination checks" actually needs. Until then this file reports the extractive
baseline and says so.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

from vrag.bench.metrics import summarize_latencies
from vrag.chunking.strategies import CrossLingualChunking, PassageNativeChunking
from vrag.data.ingest import load_corpus
from vrag.embed.encoder import get_encoder
from vrag.harness.orchestrator import PipelineConfig, RAGHarness
from vrag.index.hybrid import HybridRetriever
from vrag.llm.base import ExtractiveGenerator

# Citation markers are appended by the generators as "[chunk_id]" and must be
# stripped before scoring: they are metadata, not part of the answer text.
# Full-width brackets too: a live model emitted 【psg:1】 on Hindi prompts, which
# an ASCII-only pattern scores as "no citation" - understating citation validity
# for exactly the languages we most need to report honestly.
_CITE = re.compile(r"[\[\u3010][^\]\u3011]{1,80}[\]\u3011]")
# Indic punctuation must be stripped FIRST. The danda (U+0964) and double danda
# (U+0965) sit inside the U+0900-U+0D7F block, so the "keep Indic letters" rule
# below preserves them - leaving tokens like "है।" that can never match a gold
# "है", silently deflating Hindi F1 relative to English.
_INDIC_PUNCT = re.compile(r"[।॥]")
_PUNCT = re.compile(r"[^\w\sऀ-ൿ]", re.UNICODE)
_ARTICLES = {"a", "an", "the"}


def normalize(text: str, lang: str = "en") -> list[str]:
    """SQuAD-style normalization, extended for Indic scripts.

    Article stripping is English-specific and deliberately skipped elsewhere:
    Hindi and Tamil have no articles, and the token set would be unaffected
    anyway - but applying an English rule to Indic text is the kind of quiet
    mistake that shows up as an unexplained metric gap between languages.
    """
    text = _CITE.sub(" ", text or "").lower()
    text = _INDIC_PUNCT.sub(" ", text)
    text = _PUNCT.sub(" ", text)
    toks = text.split()
    if lang == "en":
        toks = [t for t in toks if t not in _ARTICLES]
    return toks


def token_f1(pred: str, gold: str, lang: str = "en") -> float:
    """Standard MS MARCO / SQuAD token-overlap F1."""
    p, g = normalize(pred, lang), normalize(gold, lang)
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def exact_match(pred: str, gold: str, lang: str = "en") -> float:
    return float(normalize(pred, lang) == normalize(gold, lang))


def citation_validity(response, known_chunk_ids: set[str]) -> tuple[int, int]:
    """(valid, total) cited chunk ids.

    A citation naming a chunk that does not exist is worse than no citation: it
    looks like evidence while pointing at nothing.
    """
    cited = _CITE.findall(response.answer or "")
    if not cited:
        return 0, 0
    # Strip full-width brackets too - a live model cites as 【psg:1】 in Hindi,
    # and .strip("[]") would leave those, scoring a valid citation as invalid.
    valid = sum(1 for c in cited if c.strip("[]\u3010\u3011") in known_chunk_ids)
    return valid, len(cited)


def evaluate(harness, queries, lang: str, known_ids: set[str], pace_s: float = 0.0) -> dict:
    f1s: list[float] = []
    ems: list[float] = []
    latencies: list[float] = []
    answered = abstained = ungrounded = 0
    cite_valid = cite_total = 0
    by_path: Counter[str] = Counter()
    # WHICH GENERATOR ACTUALLY PRODUCED EACH ANSWER.
    #
    # `path` does not answer this. It records whether the extractive fast path was
    # taken, so everything else is labelled "full" - including a request that tried
    # the LLM, got rate-limited, and was quietly served by the terminal extractive
    # tier. A --real-llm run on a throttled key therefore reported extractive
    # numbers under the model's name, which is the single worst thing a benchmark
    # can do. The harness already records the real provider in its trace; read it.
    by_provider: Counter[str] = Counter()
    degraded_hits: Counter[str] = Counter()

    for q in queries:
        text = q.query_in(lang)
        gold = q.answer_en if lang == "en" else (
            q.answer_hi if lang == "hi" else q.answers_by_lang.get(lang, "")
        )
        if not text or not gold:
            continue

        if pace_s:
            time.sleep(pace_s)
        t0 = time.perf_counter()
        r = harness.answer(text)
        latencies.append((time.perf_counter() - t0) * 1000)
        trace = harness.traces[-1] if harness.traces else {}
        by_provider[str(trace.get("provider") or "none")] += 1
        for d in r.degraded:
            degraded_hits[d.split(":")[0]] += 1

        if r.abstained:
            abstained += 1
            # An abstention is not a wrong answer; scoring it as F1 0.0 would
            # conflate "refused to guess" with "guessed badly" - and the whole
            # design intent is that refusing is the better failure.
            if r.refusal_reason and r.refusal_reason.value == "ungrounded_generation":
                ungrounded += 1
            continue

        answered += 1
        by_path[r.path] += 1
        f1s.append(token_f1(r.answer, gold, lang))
        ems.append(exact_match(r.answer, gold, lang))
        v, t = citation_validity(r, known_ids)
        cite_valid += v
        cite_total += t

    n = max(answered + abstained, 1)
    return {
        "lang": lang,
        "n_scored": len(f1s),
        "n_answered": answered,
        "n_abstained": abstained,
        "abstain_rate": abstained / n,
        "token_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "exact_match": sum(ems) / len(ems) if ems else 0.0,
        "citation_validity": cite_valid / cite_total if cite_total else 0.0,
        "n_citations": cite_total,
        "ungrounded_retractions": ungrounded,
        "grounding_fire_rate": ungrounded / n,
        "paths": dict(by_path),
        "providers": dict(by_provider),
        "degraded": dict(degraded_hits),
        "latency_ms": summarize_latencies(latencies) if latencies else {},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--docs", type=int, default=4000)
    ap.add_argument("--langs", default="en,hi,ta")
    ap.add_argument("--index-langs", default="hi,ta")
    ap.add_argument("--encoder", default="fastembed")
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--out", default="bench_results/answers.json")
    # Groq's free tier caps TOKENS per minute (8,000), not just requests. An
    # unpaced run burns that in ~20 queries, then every later call 429s, the
    # breaker opens, and the terminal extractive tier answers - producing a table
    # of extractive numbers printed under the model's name.
    ap.add_argument("--pace-s", type=float, default=2.8,
                    help="seconds to wait between queries on --real-llm runs")
    # The extractive fast path answers high-cosine queries without calling the
    # model at all. That is correct for the shipped pipeline and wrong for THIS
    # measurement: extractive copies context verbatim, so it is grounded by
    # construction and cannot hallucinate. Leaving it on dilutes the hallucination
    # rate with answers that were never at risk of being wrong.
    ap.add_argument("--no-fast-path", action="store_true",
                    help="route every query through the generator (use with --real-llm "
                         "to measure the model itself rather than the blended pipeline)")
    ap.add_argument("--real-llm", action="store_true",
                    help="use GroqGenerator (needs GROQ_API_KEY); otherwise extractive/mock")
    a = ap.parse_args()

    langs = [s.strip() for s in a.langs.split(",") if s.strip()]
    index_langs = [s.strip() for s in a.index_langs.split(",") if s.strip()]

    docs, queries = load_corpus(a.corpus)
    docs = docs[: a.docs]
    keep = {d.doc_id for d in docs}
    queries = [q for q in queries if set(q.relevant_doc_ids) & keep][: a.queries]

    encoder = get_encoder(a.encoder) if a.encoder == "fastembed" else get_encoder("hashing", dim=256)
    if hasattr(encoder, "warmup"):
        encoder.warmup()

    chunks = CrossLingualChunking(
        PassageNativeChunking(), aligned_langs=index_langs
    ).chunk_corpus(docs)
    known_ids = {c.chunk_id for c in chunks}
    retriever = HybridRetriever.build(chunks, encoder)

    generators = []
    provider = "extractive"
    if a.real_llm:
        from vrag.llm.groq import GroqGenerator

        g = GroqGenerator()
        if not g.available:
            raise SystemExit("--real-llm requires GROQ_API_KEY")
        generators.append(g)
        provider = f"{g.name}:{g.model}"
    # Extractive, not Mock: Mock returns the top chunk's FIRST sentence, which is
    # not the path this benchmark exists to measure. Since bug #13 the fast path
    # routes on cosine, so the sub-threshold band falls through to whatever sits
    # here - and scoring that band against Mock would understate the extractive
    # path it is meant to be reporting.
    generators.append(ExtractiveGenerator())

    harness = RAGHarness(
        retriever, encoder, generators=generators,
        # Caching would make the second occurrence of a repeated query free and
        # skew both the quality and latency figures.
        config=PipelineConfig(
            enable_cache=False,
            enable_extractive_fast_path=not a.no_fast_path,
        ),
    )

    print(f"corpus={len(docs)} docs / {len(chunks)} chunks | queries={len(queries)} | provider={provider}")
    if a.real_llm and a.pace_s:
        print(f"pacing {a.pace_s:.2f}s between queries to stay under the provider's "
              f"tokens-per-minute cap (a throttled run silently measures the "
              f"extractive fallback instead)")
    rows = [
        evaluate(harness, queries, lang, known_ids, pace_s=a.pace_s if a.real_llm else 0.0)
        for lang in langs
    ]

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"provider": provider, "rows": rows}, indent=2))

    # Refuse to let a throttled run masquerade as a model measurement. The first
    # --real-llm run this project ever did reported 0% real-model answers for
    # Tamil under the header "provider=groq:openai/gpt-oss-20b", and nothing in
    # the output said so.
    if a.real_llm:
        got: Counter[str] = Counter()
        for r in rows:
            got.update(r.get("providers", {}))
        total = sum(got.values()) or 1
        real = sum(n for k, n in got.items() if k.startswith(("groq", "cerebras")))
        share = real / total
        print(f"\nprovider mix (who actually generated each answer): {dict(got)}")
        if share < 0.95:
            print(
                f"\n*** WARNING: only {share:.0%} of answers came from the real model. ***\n"
                f"    The rest were served by the extractive fallback after the provider\n"
                f"    failed - almost always the tokens-per-minute cap. THESE NUMBERS ARE\n"
                f"    NOT A MODEL MEASUREMENT. Re-run with a larger --pace-s."
            )
        else:
            print(f"{share:.0%} of answers came from {provider} - the measurement is real.")

    hdr = f"| {'lang':4s} | {'scored':>6s} | {'F1':>6s} | {'EM':>6s} | {'cite ok':>7s} | {'abstain':>7s} | {'p50 ms':>7s} |"
    print("\n" + hdr)
    print("|" + "|".join("-" * len(c) for c in hdr.split("|")[1:-1]) + "|")
    for r in rows:
        print(
            f"| {r['lang']:4s} | {r['n_scored']:6d} | {r['token_f1']:6.3f} | {r['exact_match']:6.3f} | "
            f"{r['citation_validity']:7.3f} | {r['abstain_rate']:7.3f} | "
            f"{r['latency_ms'].get('p50', 0):7.2f} |"
        )
    if not a.real_llm:
        print("\nNOTE: extractive/mock only - both copy context verbatim, so the grounding")
        print("      rate below is near-vacuous. Re-run with --real-llm for the real")
        print("      hallucination measurement (requirement #6).")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
