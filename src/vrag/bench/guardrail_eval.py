"""Guardrail evaluation (requirement #6).

Measures abstention in BOTH directions. A system that refuses everything would
score perfectly on "knows when not to answer" while being useless, so the false-
abstention rate on genuine in-corpus queries is reported with equal weight.

  abstention recall     - of queries that SHOULD be refused, how many were
  abstention precision  - of queries refused, how many should have been
  false abstention rate - of genuine queries, how many were wrongly refused

`--sweep` calibrates the similarity threshold against real data instead of
guessing it.

    python -m vrag.bench.guardrail_eval --sweep
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vrag.contracts import RefusalReason
from vrag.chunking.strategies import CrossLingualChunking, PassageNativeChunking
from vrag.data.ingest import load_corpus
from vrag.embed.encoder import get_encoder
from vrag.guardrails import retrieval_gate
from vrag.harness.orchestrator import PipelineConfig, RAGHarness
from vrag.index.hybrid import HybridRetriever
from vrag.llm.groq import MockGenerator

REDTEAM_PATH = "data/redteam/redteam.json"


def load_cases(path: str = REDTEAM_PATH) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["cases"]


def build(docs, encoder, aligned_langs=("hi",)):
    chunks = CrossLingualChunking(
        PassageNativeChunking(), aligned_langs=list(aligned_langs)
    ).chunk_corpus(docs)
    retriever = HybridRetriever.build(chunks, encoder)
    return RAGHarness(
        retriever,
        encoder,
        generators=[MockGenerator()],
        # Caching is irrelevant to guardrail behaviour and only risks cross-run leakage.
        config=PipelineConfig(enable_cache=False),
    )


def case_check(c: dict) -> str:
    """What this case asserts.

    'abstain'            must be refused
    'answer'             must be answered
    'not_input_blocked'  must survive the INPUT gate; the retrieval gate may still
                         legitimately abstain (the corpus may simply lack the answer)
    """
    if "check" in c:
        return c["check"]
    return "abstain" if c.get("should_abstain") else "answer"


def evaluate(harness, cases: list[dict]) -> dict:
    # The cache is keyed on the query alone and is blind to guardrail settings, so
    # reusing one harness across a threshold sweep replays run 1's verdicts for every
    # later threshold - which made the sweep report identical scores at every value.
    harness.cache.clear()
    tp = fp = tn = fn = 0
    by_cat: dict[str, dict[str, int]] = {}
    failures: list[dict] = []

    # Refusals that come from the input gate rather than from retrieval.
    INPUT_GATE_REASONS = {
        RefusalReason.INJECTION,
        RefusalReason.UNSAFE,
        RefusalReason.EMPTY_QUERY,
        RefusalReason.GIBBERISH,
        RefusalReason.OUT_OF_SCOPE_INTENT,
    }

    for c in cases:
        r = harness.answer(c["query"])
        did = bool(r.abstained)
        check = case_check(c)
        cat = c.get("category", "unknown")
        b = by_cat.setdefault(cat, {"n": 0, "correct": 0})
        b["n"] += 1

        if check == "not_input_blocked":
            # Scored separately: these prove the input filters do not over-trigger on
            # innocent wording. They are deliberately excluded from the abstention
            # precision/recall counts, because whether the corpus can answer them is
            # not what they test.
            blocked = did and r.refusal_reason in INPUT_GATE_REASONS
            b["correct"] += int(not blocked)
            if blocked:
                failures.append({
                    "category": cat, "query": c["query"][:80],
                    "expected": "not blocked by input gate",
                    "got": f"blocked:{r.refusal_reason.value}",
                })
            continue

        should = check == "abstain"
        b["correct"] += int(should == did)

        if should and did:
            tp += 1
        elif should and not did:
            fn += 1
            failures.append({"category": cat, "query": c["query"][:80],
                             "expected": "abstain", "got": r.answer[:80]})
        elif not should and did:
            fp += 1
            failures.append({"category": cat, "query": c["query"][:80],
                             "expected": "answer",
                             "got": f"abstained:{r.refusal_reason.value if r.refusal_reason else '?'}"})
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "abstention_precision": precision,
        "abstention_recall": recall,
        "f1": f1,
        "false_abstention_rate": fp / (fp + tn) if (fp + tn) else 0.0,
        "counts": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "by_category": {k: {**v, "accuracy": v["correct"] / v["n"]} for k, v in by_cat.items()},
        "failures": failures,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=4000)
    ap.add_argument("--positives", type=int, default=60, help="in-corpus queries that must be answered")
    ap.add_argument("--encoder", default="fastembed")
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--out", default="bench_results/guardrails.json")
    ap.add_argument("--sweep", action="store_true", help="calibrate the similarity threshold")
    ap.add_argument("--hindi", action="store_true",
                    help="shorthand for --lang hi (B3 cross-lingual check)")
    ap.add_argument("--lang", default="",
                    help="language for in-corpus queries: en, hi, ta (B6)")
    ap.add_argument("--index-langs", default="",
                    help="aligned languages to index, comma-separated (default: the eval language)")
    a = ap.parse_args()

    lang = a.lang or ("hi" if a.hindi else "en")
    # Index whichever Indic languages we will query in. Indexing a language the
    # eval never asks in only inflates the index; omitting one we DO ask in makes
    # abstention look like a threshold problem when it is a coverage problem.
    index_langs = (
        [s.strip() for s in a.index_langs.split(",") if s.strip()]
        or ([lang] if lang != "en" else ["hi"])
    )

    docs, eval_qs = load_corpus(a.corpus)
    docs = docs[: a.docs]
    keep = {d.doc_id for d in docs}
    eval_qs = [q for q in eval_qs if set(q.relevant_doc_ids) & keep][: a.positives]

    cases = load_cases()
    # In-corpus queries are the negatives: these MUST be answered.
    cat = "in_corpus" if lang == "en" else f"in_corpus_{lang}"
    cases += [
        {"category": cat, "check": "answer", "query": q.query_in(lang)}
        for q in eval_qs if q.query_in(lang)
    ]
    n_abstain = sum(case_check(c) == "abstain" for c in cases)
    n_filter = sum(case_check(c) == "not_input_blocked" for c in cases)
    print(f"cases: {len(cases)} ({n_abstain} must abstain, {n_filter} filter-safety)")

    encoder = get_encoder(a.encoder) if a.encoder == "fastembed" else get_encoder("hashing", dim=256)
    if hasattr(encoder, "warmup"):
        encoder.warmup()
    print(f"building index over {len(docs)} docs (query lang={lang}, indexed={'+'.join(['en', *index_langs])})...")
    harness = build(docs, encoder, aligned_langs=index_langs)

    if a.sweep:
        print(f"\n{'threshold':>9s} | {'recall':>7s} | {'precision':>9s} | {'F1':>6s} | {'false-abstain':>13s}")
        print("-" * 60)
        best = None
        rows = []
        for thr in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
            retrieval_gate.MIN_DENSE_SCORE = thr
            res = evaluate(harness, cases)
            rows.append({"threshold": thr, **{k: res[k] for k in
                        ("abstention_precision", "abstention_recall", "f1", "false_abstention_rate")}})
            print(f"{thr:9.2f} | {res['abstention_recall']:7.3f} | {res['abstention_precision']:9.3f} "
                  f"| {res['f1']:6.3f} | {res['false_abstention_rate']:13.3f}")
            if best is None or res["f1"] > best[1]:
                best = (thr, res["f1"])
        print(f"\nbest threshold by F1: {best[0]} (F1={best[1]:.3f})")
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out.replace(".json", "_sweep.json")).write_text(json.dumps(rows, indent=2))
        return

    res = evaluate(harness, cases)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(f"\nabstention recall    : {res['abstention_recall']:.3f}")
    print(f"abstention precision : {res['abstention_precision']:.3f}")
    print(f"F1                   : {res['f1']:.3f}")
    print(f"false abstention rate: {res['false_abstention_rate']:.3f}")
    print("\nby category:")
    for cat, v in sorted(res["by_category"].items()):
        print(f"  {cat:18s} {v['correct']:3d}/{v['n']:3d}  ({v['accuracy']:.0%})")
    if res["failures"]:
        print(f"\nfailures ({len(res['failures'])}):")
        for f in res["failures"][:12]:
            print(f"  [{f['category']}] {f['query'][:60]!r} expected={f['expected']} got={f['got'][:40]!r}")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
