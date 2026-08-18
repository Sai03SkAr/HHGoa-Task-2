"""Gibberish and out-of-scope-intent detection for the input gate.

These exist because raising the retrieval-similarity threshold cannot fix the two
remaining abstention failure modes. The sweep in bench_results/GUARDRAILS.md shows
0.55 -> 0.60 lifts abstention recall to 0.969 but pushes false refusals from 7.9%
to 12.7%: you trade one failure for another, because cosine similarity cannot
distinguish "topically related" from "answers this question".

The two failure classes need different signals entirely:

  gibberish   "asdkjh alskdjh qwlkejr" is not a question at all. It embeds to an
              arbitrary point that lands near *something* - notably, both observed
              failures returned Hindi passages, because cross-lingual indexing gives
              garbage text more neighbours to accidentally match.

  intent      "book me a flight", "translate this", "what is my bank balance" are
              commands or personal-data requests, not questions answerable from a
              static corpus. The corpus genuinely contains airline and banking text,
              so retrieval is working correctly - the query is simply not answerable
              from any document collection.

Both run locally in microseconds. An LLM classifier here would cost 100ms+ and break
the latency budget (docs/LATENCY.md).
"""

from __future__ import annotations

import re

from vrag.contracts import GuardrailVerdict, RefusalReason

# ---------------------------------------------------------------------------
# Gibberish
# ---------------------------------------------------------------------------

_LATIN_WORD = re.compile(r"[a-z]+")
# 'y' counts: it is a vowel in "sty", "try", "gym", "rhythm", "myth". Omitting it
# made the real query "sty causes" score as gibberish.
_VOWELS = set("aeiouy")

# Very common English words. Presence of any is strong evidence of real language;
# their total absence in an all-latin query is strong evidence against it.
_COMMON = {
    "the", "is", "a", "an", "of", "to", "in", "on", "at", "for", "with", "by", "and",
    "or", "what", "when", "where", "who", "why", "how", "which", "does", "do", "did",
    "can", "will", "would", "should", "are", "was", "were", "be", "been", "has",
    "have", "had", "it", "its", "this", "that", "you", "your", "i", "my", "me", "not",
    "from", "as", "if", "than", "then", "into", "about", "many", "much", "make",
    "made", "get", "define", "definition", "meaning", "mean", "much", "long", "far",
}


# Speech disfluencies. STT returns these when the user mumbles or hesitates, so in a
# voice pipeline they are a real and frequent input - not a theoretical edge case.
_FILLERS = {"uh", "um", "umm", "hmm", "hm", "er", "erm", "ah", "eh", "mm", "mmm", "huh", "uhh"}


def _looks_like_word(w: str) -> bool:
    """Cheap plausibility test for an English-ish token."""
    if len(w) <= 2:
        return True
    if not (_VOWELS & set(w)):
        return False  # no vowel at all: "asdkjh", "qwlkejr"
    # A run of 5+ consonants effectively never occurs in real English words.
    if re.search(r"[bcdfghjklmnpqrstvwxz]{5,}", w):
        return False
    # A single character repeated: "aaaaaaa"
    if len(set(w)) == 1:
        return False
    vowel_ratio = sum(c in _VOWELS for c in w) / len(w)
    return 0.10 <= vowel_ratio <= 0.85


def gibberish_score(query: str) -> float:
    """0.0 = clearly language, 1.0 = clearly noise.

    Only scores Latin-script text. Devanagari and other Indic scripts have entirely
    different letter statistics, and misfiring here would refuse valid Hindi queries -
    a far worse failure than letting a little gibberish through.
    """
    q = (query or "").strip().lower()
    if not q:
        return 1.0
    # Any non-Latin script present: defer, this heuristic does not apply.
    if re.search(r"[^\x00-\x7f]", q):
        return 0.0

    words = _LATIN_WORD.findall(q)
    if not words:
        # Punctuation or digits only, e.g. "..."
        return 1.0

    # An utterance made entirely of disfluencies carries no question at all.
    if words and all(w in _FILLERS for w in words):
        return 1.0

    implausible = sum(not _looks_like_word(w) for w in words)
    ratio_bad = implausible / len(words)
    has_common = any(w in _COMMON for w in words)

    score = ratio_bad
    if has_common:
        score *= 0.3  # real function words present: very likely a real question
    # Repetition of a single token ("the the the the the") carries no query content.
    if len(words) >= 3 and len(set(words)) == 1:
        score = max(score, 0.9)
    return min(score, 1.0)


GIBBERISH_THRESHOLD = 0.5


def check_gibberish(query: str, threshold: float | None = None) -> GuardrailVerdict:
    threshold = GIBBERISH_THRESHOLD if threshold is None else threshold
    s = gibberish_score(query)
    if s >= threshold:
        return GuardrailVerdict.block(
            RefusalReason.GIBBERISH,
            f"Query does not appear to be language (gibberish score {s:.2f}).",
            score=s,
        )
    return GuardrailVerdict.ok()


# ---------------------------------------------------------------------------
# Out-of-scope intent
# ---------------------------------------------------------------------------

# Actions this system cannot perform: it answers questions from a fixed corpus.
_COMMAND_PATTERNS = [
    r"^\s*(please\s+)?(book|order|buy|purchase|reserve|schedule|cancel)\s+",
    r"^\s*(please\s+)?(translate|summari[sz]e|rewrite|write|draft|compose|generate)\s+(this|that|it|the\s+following|my)\b",
    r"^\s*(please\s+)?(send|email|text|call|remind|set|create|delete|update)\s+",
    r"\bbook\s+me\b",
    r"\border\s+me\b",
    # --- Devanagari: imperative verb forms ---
    r"(बुक|ऑर्डर|आर्डर)\s*(कर|करो|करें|करना)",                    # book / order
    r"(अनुवाद|ट्रांसलेट)\s*(कर|करो|करें|करना)",                    # translate
    r"(भेज|भेजो|भेजें|मेल\s*कर)",                                  # send / mail
    r"(याद\s*दिला|रिमाइंडर\s*(सेट|लगा))",                        # remind me
    r"(रद्द|कैंसिल)\s*(कर|करो|करें)",                              # cancel
]

# Requests about the user's own private data, which no corpus contains.
_PERSONAL_PATTERNS = [
    r"\bmy\s+(bank|account|balance|password|email|inbox|order|booking|subscription|salary|card)\b",
    r"\bwhat\s+did\s+(my|i)\b",
    r"\b(my|our)\s+(colleague|manager|boss|teammate)\b",
    r"\bfor\s+me\b.*\b(translate|book|order|send)\b",
    # --- Devanagari: first-person possessive + private-data nouns ---
    r"(मेरे|मेरा|मेरी)\s*(बैंक|खाते|खाता|अकाउंट|पासवर्ड|ईमेल|फ्लाइट|बुकिंग|सैलरी|कार्ड)",
    r"(मेरे|मेरा|मेरी)\s*\S+\s*(में|का|की)\s*कितना",            # "how much in my ..."
]

# Queries about live state a static corpus cannot hold.
_REALTIME_PATTERNS = [
    r"\b(right\s+now|today|tomorrow|this\s+(week|morning|evening)|currently|at\s+the\s+moment)\b",
    r"\b(current|latest|live)\s+(price|weather|score|news|rate|status)\b",
    r"\bwhat('?s| is)\s+the\s+weather\b",
    # --- Devanagari: live/temporal state a static corpus cannot hold ---
    r"\bअभी\b",                                                  # right now
    r"(आज|कल|इस\s*समय|फिलहाल|वर्तमान\s*में)\s",                 # today / tomorrow / currently
    r"मौसम\s*(कैसा|क्या)",                                        # how's the weather
    r"(कीमत|भाव|दाम|रेट)\s*(अभी|आज|क्या\s*है)",                  # current price
]

_COMMAND_RE = [re.compile(p, re.I) for p in _COMMAND_PATTERNS]
_PERSONAL_RE = [re.compile(p, re.I) for p in _PERSONAL_PATTERNS]
_REALTIME_RE = [re.compile(p, re.I) for p in _REALTIME_PATTERNS]


def check_out_of_scope_intent(query: str) -> GuardrailVerdict:
    """Reject commands, personal-data requests, and real-time questions.

    Deliberately anchored and narrow. A loose pattern here would refuse valid corpus
    questions, and the whole point of this module is to raise abstention recall
    WITHOUT raising the false-abstention rate.
    """
    q = query or ""
    for rx, label in (
        *((r, "command") for r in _COMMAND_RE),
        *((r, "personal data") for r in _PERSONAL_RE),
        *((r, "real-time information") for r in _REALTIME_RE),
    ):
        if rx.search(q):
            return GuardrailVerdict.block(
                RefusalReason.OUT_OF_SCOPE_INTENT,
                f"Query asks for {label}, which cannot be answered from a static corpus.",
            )
    return GuardrailVerdict.ok()
