"""Tests for the gate-discrimination metric.

AUC is the headline number in `bench_results/MULTILINGUAL.md` §4 and the basis
for a claim about whether the abstention threshold means anything in Tamil. A
wrong AUC would not look wrong - it would produce a plausible number in [0,1]
and quietly justify the opposite conclusion. So the properties are pinned here.
"""

import math

from vrag.bench.gate_eval import auc, quantiles, verdict


class TestAUC:
    def test_perfect_separation(self):
        assert auc(hits=[0.8, 0.9, 1.0], misses=[0.1, 0.2, 0.3]) == 1.0

    def test_perfect_inversion(self):
        assert auc(hits=[0.1, 0.2], misses=[0.8, 0.9]) == 0.0

    def test_constant_scorer_is_exactly_one_half(self):
        """The degenerate case that matters: a scorer returning one value for
        everything carries zero information. Ties counting as whole wins would
        report 1.0 and read as a perfect gate."""
        assert auc(hits=[0.5] * 4, misses=[0.5] * 4) == 0.5

    def test_complete_overlap_is_one_half(self):
        assert auc(hits=[0.2, 0.8], misses=[0.2, 0.8]) == 0.5

    def test_partial_separation_is_between(self):
        got = auc(hits=[0.6, 0.4], misses=[0.5, 0.3])
        assert 0.5 < got < 1.0
        assert got == 0.75  # 3 wins + 0 ties out of 4 pairs

    def test_single_tie_counts_as_half(self):
        assert auc(hits=[0.5], misses=[0.5]) == 0.5

    def test_empty_class_is_nan_not_zero(self):
        """A language where retrieval never missed has no miss population. That
        is 'unmeasurable', not 'AUC 0' - reporting 0.0 would read as a perfectly
        inverted gate and be the worst possible misreading."""
        assert math.isnan(auc(hits=[0.5], misses=[]))
        assert math.isnan(auc(hits=[], misses=[0.5]))

    def test_insensitive_to_monotone_rescaling(self):
        """AUC is rank-based, so it must not move when scores are shifted or
        scaled - that is exactly why it is used instead of a mean gap."""
        h, m = [0.6, 0.7], [0.2, 0.5]
        assert auc(h, m) == auc([x * 10 + 3 for x in h], [x * 10 + 3 for x in m])

    def test_unbalanced_classes(self):
        assert auc(hits=[0.9], misses=[0.1, 0.2, 0.3, 0.4]) == 1.0


class TestVerdict:
    def test_thresholds_are_ordered(self):
        assert verdict(0.90) == "discriminative"
        assert verdict(0.70) == "weak"
        assert verdict(0.60) == "very weak"
        assert verdict(0.50).startswith("none")

    def test_nan_is_reported_as_unmeasurable(self):
        assert "n/a" in verdict(float("nan"))


class TestQuantiles:
    def test_empty(self):
        assert quantiles([]) == {"n": 0}

    def test_orders_and_summarises(self):
        q = quantiles([0.3, 0.1, 0.5, 0.2, 0.4])
        assert q["n"] == 5
        assert q["min"] == 0.1
        assert q["max"] == 0.5
        assert q["median"] == 0.3

    def test_single_value(self):
        q = quantiles([0.42])
        assert q["min"] == q["max"] == q["median"] == 0.42
