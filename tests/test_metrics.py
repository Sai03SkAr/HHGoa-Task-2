from vrag.bench.metrics import (
    hit_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
    summarize_latencies,
)


class TestRecall:
    def test_full_recall(self):
        assert recall_at_k(["a", "b"], {"a", "b"}, 5) == 1.0

    def test_partial_recall(self):
        assert recall_at_k(["a", "x"], {"a", "b"}, 5) == 0.5

    def test_k_truncates(self):
        assert recall_at_k(["x", "a"], {"a"}, 1) == 0.0

    def test_no_relevant_is_zero(self):
        assert recall_at_k(["a"], set(), 5) == 0.0


class TestHit:
    def test_hit_and_miss(self):
        assert hit_at_k(["x", "a"], {"a"}, 5) == 1.0
        assert hit_at_k(["x", "y"], {"a"}, 5) == 0.0


class TestMRR:
    def test_rank_one(self):
        assert reciprocal_rank(["a"], {"a"}) == 1.0

    def test_rank_three(self):
        assert abs(reciprocal_rank(["x", "y", "a"], {"a"}) - 1 / 3) < 1e-9

    def test_beyond_k_is_zero(self):
        assert reciprocal_rank(["x"] * 20 + ["a"], {"a"}, k=10) == 0.0


class TestNDCG:
    def test_perfect_ranking_is_one(self):
        assert abs(ndcg_at_k(["a", "b"], {"a", "b"}, 10) - 1.0) < 1e-9

    def test_worse_rank_scores_lower(self):
        good = ndcg_at_k(["a", "x"], {"a"}, 10)
        bad = ndcg_at_k(["x", "a"], {"a"}, 10)
        assert good > bad

    def test_no_hits_is_zero(self):
        assert ndcg_at_k(["x"], {"a"}, 10) == 0.0

    def test_bounded_zero_one(self):
        v = ndcg_at_k(["a", "b", "c"], {"a", "c"}, 10)
        assert 0.0 <= v <= 1.0


class TestPercentile:
    def test_p100_is_max(self):
        assert percentile([1.0, 5.0, 100.0], 100) == 100.0

    def test_p50_median_ish(self):
        assert percentile([1.0, 2.0, 3.0], 50) == 2.0

    def test_empty_safe(self):
        assert percentile([], 50) == 0.0

    def test_summarize_keys(self):
        s = summarize_latencies([1.0, 2.0, 3.0, 4.0])
        assert {"p50", "p70", "p90", "p95", "p100", "mean", "n"} <= set(s)
        assert s["n"] == 4 and s["p100"] == 4.0
