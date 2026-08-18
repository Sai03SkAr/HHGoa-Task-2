import numpy as np
import pytest

from vrag.harness.cache import SemanticCache
from vrag.harness.resilience import (
    CircuitBreaker,
    CircuitOpenError,
    RetryPolicy,
    call_with_retry,
    first_working,
)


class TestRetry:
    def test_returns_on_first_success(self):
        calls = []
        assert call_with_retry(lambda: (calls.append(1), "ok")[1], sleep=lambda s: None) == "ok"
        assert len(calls) == 1

    def test_retries_until_success(self):
        n = {"i": 0}

        def flaky():
            n["i"] += 1
            if n["i"] < 3:
                raise ValueError("boom")
            return "ok"

        assert call_with_retry(flaky, RetryPolicy(max_attempts=5), sleep=lambda s: None) == "ok"
        assert n["i"] == 3

    def test_raises_after_max_attempts(self):
        n = {"i": 0}

        def always_fail():
            n["i"] += 1
            raise ValueError("nope")

        with pytest.raises(ValueError):
            call_with_retry(always_fail, RetryPolicy(max_attempts=3), sleep=lambda s: None)
        assert n["i"] == 3

    def test_deadline_stops_retrying(self):
        """A retry policy that ignores the deadline turns 200ms into seconds."""
        n = {"i": 0}

        def slow_fail():
            n["i"] += 1
            raise ValueError("x")

        with pytest.raises(ValueError):
            call_with_retry(
                slow_fail,
                RetryPolicy(max_attempts=10, base_delay_ms=500, jitter=False),
                deadline_ms=1.0,
                sleep=lambda s: None,
            )
        assert n["i"] < 10

    def test_on_retry_callback_fires(self):
        seen = []
        with pytest.raises(ValueError):
            call_with_retry(
                lambda: (_ for _ in ()).throw(ValueError("x")),
                RetryPolicy(max_attempts=3),
                sleep=lambda s: None,
                on_retry=lambda a, e: seen.append(a),
            )
        assert seen == [1, 2, 3]

    def test_backoff_is_bounded(self):
        p = RetryPolicy(base_delay_ms=10, max_delay_ms=50, jitter=False)
        assert p.delay_for(10) == 50

    def test_only_retries_listed_exceptions(self):
        with pytest.raises(KeyError):
            call_with_retry(
                lambda: (_ for _ in ()).throw(KeyError("k")),
                RetryPolicy(max_attempts=3, retry_on=(ValueError,)),
                sleep=lambda s: None,
            )


class TestCircuitBreaker:
    def test_starts_closed(self):
        assert CircuitBreaker().state == "closed"

    def test_opens_after_threshold(self):
        b = CircuitBreaker(failure_threshold=2)
        for _ in range(2):
            with pytest.raises(ValueError):
                b.call(lambda: (_ for _ in ()).throw(ValueError("x")))
        assert b.state == "open"

    def test_open_breaker_rejects_without_calling(self):
        b = CircuitBreaker(failure_threshold=1)
        with pytest.raises(ValueError):
            b.call(lambda: (_ for _ in ()).throw(ValueError("x")))
        called = []
        with pytest.raises(CircuitOpenError):
            b.call(lambda: called.append(1))
        assert called == []  # the whole point: no wasted timeout

    def test_success_resets_failures(self):
        b = CircuitBreaker(failure_threshold=3)
        with pytest.raises(ValueError):
            b.call(lambda: (_ for _ in ()).throw(ValueError("x")))
        b.call(lambda: "ok")
        assert b.state == "closed" and b._failures == 0

    def test_half_open_after_recovery_window(self):
        b = CircuitBreaker(failure_threshold=1, recovery_time_s=0.0)
        with pytest.raises(ValueError):
            b.call(lambda: (_ for _ in ()).throw(ValueError("x")))
        assert b.state == "half_open" and b.allow()


class TestFallbackChain:
    def test_first_success_wins(self):
        name, val = first_working([("a", lambda: "A"), ("b", lambda: "B")])
        assert (name, val) == ("a", "A")

    def test_falls_through_to_next(self):
        name, val = first_working(
            [("a", lambda: (_ for _ in ()).throw(ValueError("x"))), ("b", lambda: "B")]
        )
        assert (name, val) == ("b", "B")

    def test_all_failing_raises(self):
        with pytest.raises(RuntimeError, match="all providers failed"):
            first_working([("a", lambda: (_ for _ in ()).throw(ValueError("x")))])

    def test_open_breaker_skips_provider(self):
        b = CircuitBreaker(failure_threshold=1, name="a")
        b.record_failure()
        name, val = first_working(
            [("a", lambda: "A"), ("b", lambda: "B")], breakers={"a": b}
        )
        assert name == "b"


class TestSemanticCache:
    def test_exact_hit(self):
        c = SemanticCache()
        c.put("what is a corporation", "ANSWER")
        val, how = c.get("what is a corporation")
        assert val == "ANSWER" and how == "exact"

    def test_normalizes_whitespace_and_case(self):
        c = SemanticCache()
        c.put("What  IS a Corporation", "A")
        assert c.get("what is a corporation")[1] == "exact"

    def test_miss_returns_none(self):
        assert SemanticCache().get("anything") == (None, "miss")

    def test_semantic_hit_on_near_duplicate(self):
        c = SemanticCache(similarity_threshold=0.95)
        v = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        c.put("original query", "A", vector=v)
        near = np.array([0.99, 0.01, 0.0], dtype=np.float32)
        val, how = c.get("totally different words", vector=near)
        assert val == "A" and how == "semantic"

    def test_dissimilar_vector_misses(self):
        c = SemanticCache(similarity_threshold=0.97)
        c.put("q", "A", vector=np.array([1.0, 0.0], dtype=np.float32))
        assert c.get("other", vector=np.array([0.0, 1.0], dtype=np.float32))[1] == "miss"

    def test_lru_eviction(self):
        c = SemanticCache(max_size=2)
        c.put("a", 1); c.put("b", 2); c.put("c", 3)
        assert len(c) == 2 and c.get("a")[0] is None

    def test_ttl_expiry(self):
        c = SemanticCache(ttl_s=0.0)
        c.put("a", 1)
        assert c.get("a")[0] is None

    def test_stats_track_hit_rate(self):
        c = SemanticCache()
        c.put("a", 1)
        c.get("a"); c.get("zzz")
        s = c.stats
        assert s["hits_exact"] == 1 and s["misses"] == 1 and s["hit_rate"] == 0.5

    def test_clear(self):
        c = SemanticCache(); c.put("a", 1); c.clear()
        assert len(c) == 0
