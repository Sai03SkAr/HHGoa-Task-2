"""Devanagari -> Latin romanization, for scoring code-mixed STT output.

The problem this solves
----------------------
The 10 code-mixed clips in `bench_results/stt_manifest.jsonl` were hand-authored
in romanized Latin ("mujhe corporation ka definition batao"). Every STT provider
correctly returns *native mixed script* instead - Hindi in Devanagari, English
left in Latin:

    ref  mujhe corporation ka definition batao
    hyp  मुझे Corporation का Definition बताओ।

Word for word that is a perfect transcription. Raw string WER scores it at ~0.8,
because it never transliterates across scripts. That is what made the reported
hi-en WER of 0.587 misleading rather than wrong - it measured the script gap,
not the provider.

Why it is written here instead of installed
-------------------------------------------
`indic-transliteration` would do the mapping, but the mapping was never the hard
part. Romanization is many-to-many - मुझे is "mujhe" or "mujhey", कितनी is
"kitni" or "kitani" - so a scheme-exact library output still fails to match
hand-typed Hinglish. What makes the comparison work is the *canonical reduction*
below, which both sides pass through. That has to be written and tested either
way, and the character table it needs is 60 lines. The repo has no runtime
dependency beyond the standard library elsewhere, and a benchmark is a poor
reason to be the first.

Schwa deletion is the one genuinely hard piece
----------------------------------------------
Devanagari consonants carry an inherent 'a'. Transcribed literally, कितनी is
"kitanii" and करने is "karane" - but Hindi deletes those schwas, and a human
types "kitni" and "karne". Without deletion the normalizer produces words that
are wrong in a new way instead of right. The rule implemented is the standard
one (Choudhury & Basu): drop a word-final schwa, and drop a medial schwa that
sits between two consonants where a vowel follows.

This is lossy on purpose, and lossiness is the risk: reduce hard enough and every
word matches every other, which would turn a real error into a clean number. That
is what `tests/test_translit.py` guards - a list of genuinely different Hindi
words that must stay different after normalization.
"""

from __future__ import annotations

import re

# Independent vowels.
_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ii", "उ": "u", "ऊ": "uu",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
    "ऍ": "e", "ऑ": "o", "ॠ": "ri",
}

# Dependent vowel signs (matras): replace a consonant's inherent 'a'.
_MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ii", "ु": "u", "ू": "uu", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॅ": "e", "ॉ": "o",
}

# Consonants, WITHOUT the inherent vowel - it is added by the assembler below.
_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "ळ": "l",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
    # Precomposed nukta forms, mostly Perso-Arabic loans.
    "क़": "q", "ख़": "kh", "ग़": "g", "ज़": "z", "ड़": "r", "ढ़": "rh", "फ़": "f",
}

_VIRAMA = "्"      # halant: kills the inherent vowel
_NUKTA = "़"
_ANUSVARA = "ं"    # ं  -> nasal n
_CHANDRABINDU = "ँ"  # ँ  -> nasal n
_VISARGA = "ः"     # ः  -> h
_INHERENT = "a"

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_DIGITS = {chr(0x0966 + i): str(i) for i in range(10)}


def has_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI.search(text or ""))


def _syllables(word: str) -> list[tuple[str, str]]:
    """Split a Devanagari word into (consonant cluster, vowel) units.

    A unit's vowel is "" only when a virama killed it, which is what keeps
    conjuncts like क्या ("kya") from becoming "kaya".
    """
    units: list[list[str]] = []
    i = 0
    n = len(word)
    while i < n:
        ch = word[i]
        nxt = word[i + 1] if i + 1 < n else ""
        # Combine a base consonant with a following nukta before lookup.
        if nxt == _NUKTA and (ch + nxt) in _CONSONANTS:
            ch, i = ch + nxt, i + 1
            nxt = word[i + 1] if i + 1 < n else ""

        if ch in _CONSONANTS:
            units.append([_CONSONANTS[ch], _INHERENT])
            i += 1
            # A consonant may be followed by a matra, a virama, or nothing.
            while i < n:
                c = word[i]
                if c in _MATRAS:
                    units[-1][1] = _MATRAS[c]
                elif c == _VIRAMA:
                    units[-1][1] = ""
                elif c in (_ANUSVARA, _CHANDRABINDU):
                    units[-1][1] += "n"
                elif c == _VISARGA:
                    units[-1][1] += "h"
                elif c == _NUKTA:
                    pass  # unmapped nukta combination: ignore the mark
                else:
                    break
                i += 1
            continue

        if ch in _VOWELS:
            units.append(["", _VOWELS[ch]])
            i += 1
            while i < n and word[i] in (_ANUSVARA, _CHANDRABINDU, _VISARGA):
                units[-1][1] += "n" if word[i] != _VISARGA else "h"
                i += 1
            continue

        if ch in _DIGITS:
            units.append([_DIGITS[ch], ""])
        elif ch in (_ANUSVARA, _CHANDRABINDU):
            if units:
                units[-1][1] += "n"
        elif ch not in (_VIRAMA, _NUKTA, _VISARGA):
            # Latin or punctuation embedded mid-word: pass it through.
            units.append([ch, ""])
        i += 1
    return [(c, v) for c, v in units]


def _delete_schwas(units: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Drop the inherent 'a' where Hindi drops it.

    Word-final first (कितनी's final unit is "nii", निगम's is "ma" -> "m"), then
    medial: a schwa between two consonants, where the following unit carries a
    vowel of its own, is not pronounced. करने ka-ra-ne -> "karne".
    """
    out = [[c, v] for c, v in units]
    # Word-final schwa. Never on a one-unit word: "का" must stay "kaa" and "न"
    # must stay "na" rather than collapsing to a bare consonant.
    if len(out) > 1 and out[-1][1] == _INHERENT and out[-1][0]:
        out[-1][1] = ""
    for i in range(len(out) - 1, 0, -1):
        if i == len(out) - 1:
            continue
        cur, nxt = out[i], out[i + 1]
        if cur[1] == _INHERENT and cur[0] and nxt[0] and nxt[1]:
            cur[1] = ""
    return [(c, v) for c, v in out]


def romanize(word: str) -> str:
    """Devanagari -> Latin. Text with no Devanagari is returned unchanged."""
    if not has_devanagari(word):
        return word
    units = _delete_schwas(_syllables(word))
    return "".join(c + v for c, v in units)


# The canonical reduction, applied to BOTH sides of a comparison.
#
# Each rule collapses a romanization choice a human could legitimately make
# either way. They are deliberately few: every extra rule buys a better-looking
# number and costs the ability to tell two words apart.
#
# THE VOWEL-LENGTH COLLAPSE IS THE EXPENSIVE ONE, and it is kept on measurement,
# not on taste. Over the 10 code-mixed clips (mean hi-en WER, Groq whisper-v3
# hypotheses):
#
#   with the doubled-vowel collapse       0.299
#   without it                            0.520
#
# It is worth 0.22 WER, which is most of what this module recovers. What it
# costs is real: aa -> a and ii -> i make Hindi's phonemic vowel length
# invisible, so काम/कम ("work"/"less") and दिन/दीन ("day"/"poor") normalize to
# the same token. That is tested and pinned in tests/test_translit.py rather
# than left to be discovered.
#
# It is an acceptable trade HERE and would not be everywhere. WER compares a
# hypothesis against its own reference sentence, not against a dictionary: a
# false match needs the provider to have actually heard "काम" where the
# reference said "कम", which is a narrow and rare confusion. In exchange, every
# legitimate romanization difference between a hand-typed reference and a
# provider's output matches. Do not import `canonical` for anything that needs
# to tell two Hindi words apart - that is not what it is for.
_CANON: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"ee"), "i"),      # "kitnee" / "kitni"
    (re.compile(r"oo"), "u"),      # "kaun" / "koon"
    (re.compile(r"ei"), "e"),      # "mein" / "men"
    (re.compile(r"([aeiou])\1+"), r"\1"),   # aa -> a, ii -> i: matra vs plain
    (re.compile(r"([^aeiou])\1+"), r"\1"),  # "hillary" -> "hilary"
    (re.compile(r"([bcdgjkpt])h"), r"\1"),  # aspiration is inaudible in typing
    (re.compile(r"v"), "w"),       # "video" / "widio"
    (re.compile(r"z"), "j"),       # "zaroori" / "jaroori"
    (re.compile(r"y$"), "i"),      # "kitny" / "kitni"
)


def canonical(word: str) -> str:
    """Reduce a Latin token to the form both spellings of it share."""
    w = word.lower()
    for pattern, repl in _CANON:
        w = pattern.sub(repl, w)
    return w


def normalize_token(token: str) -> str:
    """Romanize if needed, then canonicalize. The comparison key for one word."""
    return canonical(romanize(token))
