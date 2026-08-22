"""Devanagari romanization for code-mixed WER scoring.

The point of this file is the second class. A normalizer that reduces hard
enough makes every word match every other one, which converts a real
transcription error into a clean-looking number - the exact failure the
PERSON_A_HANDOFF section on this asked to be guarded against before the
normalizer shipped.
"""

import pytest

from vrag.bench.stt_eval import word_error_rate
from vrag.bench.translit import canonical, has_devanagari, normalize_token, romanize


class TestRomanize:
    def test_latin_text_is_returned_untouched(self):
        assert romanize("corporation") == "corporation"
        assert romanize("H.") == "H."

    def test_matra_replaces_the_inherent_vowel(self):
        assert romanize("का") == "kaa"
        assert romanize("के") == "ke"
        assert romanize("से") == "se"

    def test_virama_kills_the_inherent_vowel(self):
        """क्या must not become 'kaya' - the conjunct is the whole point."""
        assert romanize("क्या") == "kyaa"

    def test_anusvara_becomes_a_nasal(self):
        assert romanize("हैं") == "hain"
        assert romanize("में") == "men"

    @pytest.mark.parametrize(
        "deva,latin",
        [
            ("कितनी", "kitnii"),   # not "kitanii"
            ("करने", "karne"),     # not "karane"
            ("सकती", "saktii"),    # not "sakatii"
            ("निगम", "nigam"),     # not "nigama"
            ("होते", "hote"),
        ],
    )
    def test_schwa_deletion(self, deva, latin):
        """Without this the output is wrong in a new way rather than right."""
        assert romanize(deva) == latin

    def test_single_syllable_keeps_its_vowel(self):
        """Final-schwa deletion must not reduce a word to a bare consonant."""
        assert romanize("न") == "na"
        assert romanize("का") == "kaa"

    def test_embedded_latin_survives_a_mixed_token(self):
        assert "pylori" in romanize("pylori")

    def test_has_devanagari(self):
        assert has_devanagari("मुझे")
        assert has_devanagari("H. pylori से")
        assert not has_devanagari("hello world")


class TestDoesNotOverNormalize:
    """Genuinely different words must stay different.

    These are the pairs the reduction is allowed to cost nothing on: differing
    consonants, aspiration that changes the consonant, gender endings, and
    singular/plural. If one of these ever starts passing as equal, the WER
    numbers in bench_results/STT.md stop meaning anything.
    """

    @pytest.mark.parametrize(
        "a,b",
        [
            ("कब", "जब"),        # kab / jab - when / when(rel)
            ("कम", "गम"),        # kam / gam - less / sorrow
            ("मुझे", "तुझे"),     # mujhe / tujhe - to me / to you
            ("है", "हैं"),        # hai / hain - is / are
            ("कितना", "कितनी"),  # masculine / feminine
            ("होता", "होती"),
            ("सब", "शब"),
            ("अंतर", "अंदर"),    # antar / andar - difference / inside
            ("देश", "दश"),
            ("राज", "राख"),
        ],
    )
    def test_distinct_words_stay_distinct(self, a, b):
        assert normalize_token(a) != normalize_token(b)

    def test_different_english_words_stay_distinct(self):
        for a, b in [("inventor", "innovator"), ("price", "prize"), ("cost", "coast")]:
            assert canonical(a) != canonical(b)

    def test_an_empty_reference_is_not_silently_perfect(self):
        assert word_error_rate("", "मुझे कुछ बताओ", translit=True) == 1.0


class TestKnownCollapses:
    """Vowel length is NOT preserved, and that is a priced decision.

    aa -> a and ii -> i are what let a hand-typed "aaj"/"aj" or "kitni"/"kitnee"
    match, and they are worth 0.22 mean WER on the code-mixed clips (0.299 with,
    0.520 without). The cost is that Hindi's phonemic vowel length disappears.
    Pinned here so the limitation is a documented property rather than a
    surprise - see the comment above `_CANON` in bench/translit.py.
    """

    @pytest.mark.parametrize("a,b", [("काम", "कम"), ("दिन", "दीन"), ("बाल", "बल")])
    def test_vowel_length_minimal_pairs_collapse(self, a, b):
        assert normalize_token(a) == normalize_token(b)


class TestWordErrorRateIntegration:
    """Against the real thing: a provider's actual mixed-script output."""

    REF = "mujhe corporation ka definition batao"
    HYP = "मुझे Corporation का Definition बताओ।"

    def test_raw_wer_punishes_a_perfect_transcription(self):
        """This is the 0.587 in STT.md: the script gap, not provider error."""
        assert word_error_rate(self.REF, self.HYP) >= 0.5

    def test_normalized_wer_scores_it_correctly(self):
        assert word_error_rate(self.REF, self.HYP, translit=True) == 0.0

    def test_a_real_error_still_scores_as_an_error(self):
        """Normalization must not launder a wrong word into a right one."""
        wrong = "मुझे Corporation का Definition समझाओ।"  # batao -> samjhao
        assert word_error_rate(self.REF, wrong, translit=True) > 0.0

    def test_english_only_clips_are_unaffected(self):
        """en references and hypotheses are already one script; normalizing
        them could only hide a real substitution."""
        ref, hyp = "what is hightail software", "what is hightail software"
        assert word_error_rate(ref, hyp) == word_error_rate(ref, hyp, translit=True) == 0.0
