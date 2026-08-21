"""Offline tests for the STT benchmark's own scoring logic.

Added after the live A2 run (Aug 2026) surfaced a bug in the harness itself:
word_error_rate() did no case/punctuation normalization, so a perfect
transcription like "What is Hightail software?" against a lowercased,
unpunctuated reference scored as fully wrong. See stt_eval.py's
_normalize_words docstring.
"""

from vrag.bench.stt_eval import word_error_rate


def test_case_and_punctuation_differences_do_not_count_as_errors():
    ref = "what is hightail software"
    hyp = "What is Hightail software?"
    assert word_error_rate(ref, hyp) == 0.0


def test_real_word_substitution_still_counts():
    ref = "what is hightail software"
    hyp = "what is hilltop software"
    assert word_error_rate(ref, hyp) == 0.25


def test_devanagari_danda_is_stripped_as_punctuation():
    ref = "मुझे corporation का definition बताओ"
    hyp = "मुझे corporation का definition बताओ।"
    assert word_error_rate(ref, hyp) == 0.0


def test_empty_reference_and_empty_hypothesis():
    assert word_error_rate("", "") == 0.0
    assert word_error_rate("", "hello") == 1.0
