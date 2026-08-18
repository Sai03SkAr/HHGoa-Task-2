"""Standard IR metrics, computed against MSMARCO-XI's `is_selected` labels."""

from __future__ import annotations

import math


def recall_at_k(retrieved_doc_ids: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = len(set(retrieved_doc_ids[:k]) & relevant)
    return hits / len(relevant)


def hit_at_k(retrieved_doc_ids: list[str], relevant: set[str], k: int) -> float:
    """1.0 if any relevant doc appears in the top k."""
    return 1.0 if set(retrieved_doc_ids[:k]) & relevant else 0.0


def reciprocal_rank(retrieved_doc_ids: list[str], relevant: set[str], k: int = 10) -> float:
    for i, d in enumerate(retrieved_doc_ids[:k], start=1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved_doc_ids: list[str], relevant: set[str], k: int = 10) -> float:
    """Binary-gain nDCG."""
    dcg = 0.0
    for i, d in enumerate(retrieved_doc_ids[:k], start=1):
        if d in relevant:
            dcg += 1.0 / math.log2(i + 1)
    ideal_n = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_n + 1))
    return dcg / idcg if idcg else 0.0


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile. P100 is the true max, which is what we report."""
    if not values:
        return 0.0
    s = sorted(values)
    if p >= 100:
        return s[-1]
    idx = max(0, math.ceil(p / 100.0 * len(s)) - 1)
    return s[min(idx, len(s) - 1)]


def summarize_latencies(values: list[float]) -> dict[str, float]:
    return {
        "p50": percentile(values, 50),
        "p70": percentile(values, 70),
        "p90": percentile(values, 90),
        "p95": percentile(values, 95),
        "p100": percentile(values, 100),
        "mean": sum(values) / len(values) if values else 0.0,
        "n": len(values),
    }
