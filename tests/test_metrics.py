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


class TestAnswerMetrics:
    """C5: token-F1 / EM / citation validity for answer quality."""

    def test_identical_scores_one(self):
        from vrag.bench.answer_eval import token_f1

        assert token_f1("a corporation is a legal entity", "a corporation is a legal entity") == 1.0

    def test_disjoint_scores_zero(self):
        from vrag.bench.answer_eval import token_f1

        assert token_f1("completely different words", "corporation legal entity") == 0.0

    def test_citations_stripped_before_scoring(self):
        """Citation markers are metadata. Counting them as answer tokens would
        penalise exactly the behaviour we want the model to exhibit."""
        from vrag.bench.answer_eval import token_f1

        assert token_f1("Paris is the capital. [strategy:p0:0]", "Paris is the capital") == 1.0

    def test_danda_stripped_so_hindi_is_not_penalised(self):
        """Regression: the danda U+0964 sits INSIDE the U+0900-U+0D7F block, so a
        'keep Indic characters' rule preserves it, leaving 'है।' unable to match a
        gold 'है' - a silent systematic penalty on Hindi only."""
        from vrag.bench.answer_eval import normalize, token_f1

        assert "है" in normalize("दिल्ली है।", "hi")
        assert "है।" not in normalize("दिल्ली है।", "hi")
        assert token_f1("राजधानी नई दिल्ली है।", "राजधानी नई दिल्ली है", "hi") == 1.0

    def test_articles_stripped_only_for_english(self):
        from vrag.bench.answer_eval import normalize

        assert normalize("the a an corporation", "en") == ["corporation"]
        assert "the" in normalize("the a an corporation", "hi")

    def test_exact_match_is_case_and_punct_insensitive(self):
        from vrag.bench.answer_eval import exact_match

        assert exact_match("The Cat.", "the cat") == 1.0
        assert exact_match("the cat", "the dog") == 0.0

    def test_citation_validity_flags_nonexistent_chunks(self):
        """A citation pointing at nothing looks like evidence while being none."""
        from vrag.bench.answer_eval import citation_validity

        class R:
            answer = "Paris is the capital. [real:1] [ghost:9]"

        valid, total = citation_validity(R(), {"real:1"})
        assert (valid, total) == (1, 2)

    def test_uncited_answer_reports_no_citations(self):
        from vrag.bench.answer_eval import citation_validity

        class R:
            answer = "Paris is the capital."

        assert citation_validity(R(), {"real:1"}) == (0, 0)

    def test_empty_prediction_scores_zero_not_crash(self):
        from vrag.bench.answer_eval import token_f1

        assert token_f1("", "something") == 0.0


class TestGenerationEvalScoring:
    """Scoring helpers for the corpus-free generation benchmark.

    The language check exists because a live model answered the English question
    "can h pylori cause vomiting" in fluent German, under a prompt that told it
    to answer in the question's language.
    """

    def test_indic_answer_to_an_english_question_is_flagged(self):
        from vrag.bench.generation_eval import answer_script_ok

        assert answer_script_ok("en", "A corporation is a legal entity.")
        assert not answer_script_ok("en", "निगम एक कानूनी इकाई है।")

    def test_indic_answers_must_be_in_their_own_script(self):
        from vrag.bench.generation_eval import answer_script_ok

        assert answer_script_ok("hi", "निगम एक कानूनी इकाई है।")
        assert not answer_script_ok("hi", "A corporation is a legal entity.")
        assert answer_script_ok("ta", "நிறுவனம் என்பது ஒரு சட்டப்பூர்வ அமைப்பு.")
        assert not answer_script_ok("ta", "निगम एक कानूनी इकाई है।")

    def test_latin_proper_nouns_inside_an_indic_answer_are_allowed(self):
        """Requiring a pure Indic answer would fail correct output: real Hindi
        and Tamil answers carry Latin-script units and names."""
        from vrag.bench.generation_eval import answer_script_ok

        assert answer_script_ok("hi", "इसकी कीमत 400 USD है।")
        assert answer_script_ok("ta", "இதன் விலை 400 USD ஆகும்.")

    def test_chunk_id_in_a_citation_never_counts_as_wrong_language(self):
        """`contextual_passage:p0:0` is Latin text inside every Hindi answer."""
        from vrag.bench.generation_eval import answer_script_ok

        assert answer_script_ok("hi", "निगम एक कानूनी इकाई है। [contextual_passage:p0:0]")
        assert not answer_script_ok("en", "उत्तर। [contextual_passage:p0:0]")
