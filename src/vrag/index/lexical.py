"""In-process BM25.

The lexical half of hybrid retrieval. Dense embeddings are weak on rare proper
nouns, product codes and numbers - exactly the tokens MS MARCO questions hinge
on. BM25 catches those. Implemented directly (rather than pulling rank_bm25) to
keep the query path allocation-light and dependency-free.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

# Indic vowel signs (matras) are Unicode category Mn/Mc, which Python's `\w`
# does NOT match - it only matches alphanumerics. So r"\w+" splits "भारत" into
# ["भ", "रत"], shredding every Hindi term into meaningless fragments and
# destroying lexical recall on half the corpus. The explicit range U+0900-U+0D7F
# spans Devanagari through Malayalam (every script in MSMARCO-XI) including
# their combining marks.
_TOKEN = re.compile(r"[0-9A-Za-z_\u0900-\u0D7F\u200c\u200d]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Tokenizer that keeps Indic words intact (see _TOKEN)."""
    return _TOKEN.findall(str(text).lower())


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_ids: list[str] = []
        self.doc_len: list[int] = []
        self.avgdl: float = 0.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.df: Counter = Counter()
        self.n_docs: int = 0

    def build(self, doc_ids: list[str], texts: list[str]) -> "BM25Index":
        self.doc_ids = list(doc_ids)
        self.doc_len = []
        self.postings = defaultdict(list)
        self.df = Counter()
        for idx, text in enumerate(texts):
            toks = tokenize(text)
            self.doc_len.append(len(toks))
            tf = Counter(toks)
            for term, freq in tf.items():
                self.postings[term].append((idx, freq))
                self.df[term] += 1
        self.n_docs = len(self.doc_ids)
        self.avgdl = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0
        return self

    def _idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        if not self.n_docs:
            return []
        scores: dict[int, float] = defaultdict(float)
        for term in tokenize(query):
            idf = self._idf(term)
            if idf == 0.0:
                continue
            for idx, freq in self.postings.get(term, ()):
                dl = self.doc_len[idx] or 1
                denom = freq + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                scores[idx] += idf * (freq * (self.k1 + 1)) / (denom or 1)
        top = sorted(scores.items(), key=lambda x: -x[1])[:k]
        return [(self.doc_ids[i], s) for i, s in top]
