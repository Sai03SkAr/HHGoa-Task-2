"""The chunking strategies benchmarked in bench/retrieval.

Seven strategies across three families:

  Baselines      1. passage_native   2. fixed_size
  Structural     3. sentence_window  4. semantic       5. proposition
  Decorators     6. contextual       7. cross_lingual

The decorators wrap any base strategy rather than reimplementing splitting,
so "contextual sentence-window" is a composition, not a new class. That is what
lets us sweep a strategy matrix cheaply instead of hand-writing every combination.
"""

from __future__ import annotations

import re
from typing import Callable, Sequence

import numpy as np

from vrag.chunking.base import (
    ChunkingStrategy,
    Document,
    detokenize,
    split_sentences,
    word_tokens,
)
from vrag.contracts import Chunk

EncodeFn = Callable[[Sequence[str]], np.ndarray]


# --------------------------------------------------------------------------
# 1. Passage-native: the honest baseline
# --------------------------------------------------------------------------


class PassageNativeChunking(ChunkingStrategy):
    """One chunk per document.

    MS MARCO passages are already human-curated atomic answer units, so this is
    a genuinely strong baseline. Any strategy that cannot beat it is dead weight
    and gets cut.
    """

    name = "passage_native"

    def chunk(self, doc: Document) -> list[Chunk]:
        if not doc.text.strip():
            return []
        return [
            Chunk(
                chunk_id=self._mk_id(doc.doc_id, 0),
                text=doc.text,
                doc_id=doc.doc_id,
                strategy=self.name,
                lang=doc.lang,
                metadata=dict(doc.metadata),
            )
        ]


# --------------------------------------------------------------------------
# 2. Fixed-size + overlap: the control the brief warns about
# --------------------------------------------------------------------------


class FixedSizeChunking(ChunkingStrategy):
    """Sliding token window. Included as the naive control we must beat."""

    name = "fixed_size"

    def __init__(self, size: int = 256, overlap: int = 64):
        if overlap >= size:
            raise ValueError("overlap must be smaller than size")
        self.size = size
        self.overlap = overlap
        self.name = f"fixed_{size}_{overlap}"

    def chunk(self, doc: Document) -> list[Chunk]:
        toks = word_tokens(doc.text)
        if not toks:
            return []
        step = self.size - self.overlap
        out: list[Chunk] = []
        for i in range(0, len(toks), step):
            window = toks[i : i + self.size]
            if not window:
                break
            out.append(
                Chunk(
                    chunk_id=self._mk_id(doc.doc_id, len(out)),
                    text=detokenize(window),
                    doc_id=doc.doc_id,
                    strategy=self.name,
                    lang=doc.lang,
                    metadata=dict(doc.metadata),
                )
            )
            if i + self.size >= len(toks):
                break
        return out


# --------------------------------------------------------------------------
# 3. Sentence-window (small-to-big)
# --------------------------------------------------------------------------


class SentenceWindowChunking(ChunkingStrategy):
    """Embed one sentence, but hand the model a wider window at generation time.

    Precision of a small embedding target, context of a large one. `parent_text`
    carries the wide window; the index only ever sees `text`.
    """

    name = "sentence_window"

    def __init__(self, window: int = 2):
        self.window = window
        self.name = f"sentence_window_{window}"

    def chunk(self, doc: Document) -> list[Chunk]:
        sents = split_sentences(doc.text)
        if not sents:
            return []
        out: list[Chunk] = []
        for i, s in enumerate(sents):
            lo = max(0, i - self.window)
            hi = min(len(sents), i + self.window + 1)
            out.append(
                Chunk(
                    chunk_id=self._mk_id(doc.doc_id, i),
                    text=s,
                    parent_text=" ".join(sents[lo:hi]),
                    doc_id=doc.doc_id,
                    strategy=self.name,
                    lang=doc.lang,
                    metadata={**doc.metadata, "sent_idx": i},
                )
            )
        return out


# --------------------------------------------------------------------------
# 4. Semantic / breakpoint chunking
# --------------------------------------------------------------------------


class SemanticChunking(ChunkingStrategy):
    """Split where consecutive-sentence similarity drops below a percentile.

    Produces topic-coherent chunks whose boundaries follow meaning rather than a
    token count. Costs an embedding pass at build time; zero query-time cost.
    """

    name = "semantic"

    def __init__(
        self,
        encode: EncodeFn,
        percentile: float = 25.0,
        max_tokens: int = 400,
        min_sentences: int = 1,
    ):
        self.encode = encode
        self.percentile = percentile
        self.max_tokens = max_tokens
        self.min_sentences = min_sentences
        self.name = f"semantic_p{int(percentile)}"

    def chunk(self, doc: Document) -> list[Chunk]:
        sents = split_sentences(doc.text)
        if not sents:
            return []
        if len(sents) <= self.min_sentences + 1:
            return [
                Chunk(
                    chunk_id=self._mk_id(doc.doc_id, 0),
                    text=doc.text,
                    doc_id=doc.doc_id,
                    strategy=self.name,
                    lang=doc.lang,
                    metadata=dict(doc.metadata),
                )
            ]

        vecs = np.asarray(self.encode(sents), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        unit = vecs / norms
        sims = np.sum(unit[:-1] * unit[1:], axis=1)

        # Breakpoint wherever adjacent similarity sits in the bottom percentile.
        threshold = float(np.percentile(sims, self.percentile))
        groups: list[list[str]] = [[sents[0]]]
        for i, s in enumerate(sents[1:]):
            cur_tokens = len(word_tokens(" ".join(groups[-1])))
            over_budget = cur_tokens + len(word_tokens(s)) > self.max_tokens
            if (sims[i] <= threshold and len(groups[-1]) >= self.min_sentences) or over_budget:
                groups.append([s])
            else:
                groups[-1].append(s)

        return [
            Chunk(
                chunk_id=self._mk_id(doc.doc_id, i),
                text=" ".join(g),
                doc_id=doc.doc_id,
                strategy=self.name,
                lang=doc.lang,
                metadata=dict(doc.metadata),
            )
            for i, g in enumerate(groups)
        ]


# --------------------------------------------------------------------------
# 5. Proposition / atomic-fact chunking
# --------------------------------------------------------------------------


class PropositionChunking(ChunkingStrategy):
    """Decompose text into atomic, independently-retrievable clauses.

    The literature version uses an offline LLM pass. Over ~200k passages that is
    hours of latency and real spend, so this is the deterministic approximation:
    split on sentence boundaries then on coordinating conjunctions and semicolons,
    and re-attach fragments too short to stand alone. Captures most of the
    precision benefit at zero API cost. The LLM variant is a documented upgrade
    path, not a blocker.
    """

    name = "proposition"

    # Capturing group: the separator is retained so a merge-back can restore the
    # original wording instead of silently corrupting it.
    _SPLIT_RE = re.compile(
        r"(;\s*|\s+and\s+|\s+but\s+|\s+which\s+|\s+while\s+|\s+whereas\s+)"
    )

    def __init__(self, min_words: int = 4):
        self.min_words = min_words

    def _decompose(self, sentence: str) -> list[str]:
        pieces = self._SPLIT_RE.split(sentence)
        if len(pieces) == 1:
            return [sentence.strip()] if sentence.strip() else []

        # pieces alternates: [text, sep, text, sep, text, ...]
        segments: list[tuple[str, str]] = [(pieces[0], "")]
        for i in range(1, len(pieces) - 1, 2):
            segments.append((pieces[i + 1], pieces[i]))

        merged: list[str] = []
        for text, sep in segments:
            text = text.strip()
            if not text:
                continue
            too_short = len(word_tokens(text)) < self.min_words
            if merged and (too_short or len(word_tokens(merged[-1])) < self.min_words):
                # Restore the original separator so the merged text stays faithful.
                merged[-1] = f"{merged[-1]}{sep if sep.strip() else ' '}{text}".strip()
            else:
                merged.append(text)
        return [m for m in merged if m]

    def chunk(self, doc: Document) -> list[Chunk]:
        sents = split_sentences(doc.text)
        if not sents:
            return []
        out: list[Chunk] = []
        for s in sents:
            for prop in self._decompose(s):
                out.append(
                    Chunk(
                        chunk_id=self._mk_id(doc.doc_id, len(out)),
                        text=prop,
                        # Full passage as parent: propositions are precise to match
                        # but too thin to answer from.
                        parent_text=doc.text,
                        doc_id=doc.doc_id,
                        strategy=self.name,
                        lang=doc.lang,
                        metadata=dict(doc.metadata),
                    )
                )
        return out


# --------------------------------------------------------------------------
# 6. Contextual chunking (decorator)
# --------------------------------------------------------------------------


class ContextualChunking(ChunkingStrategy):
    """Prepend a compact context header to each chunk before it is embedded.

    Anthropic's contextual-retrieval trick, in its deterministic form: the header
    is built from metadata we already have (title, query_type, the document's
    opening sentence) instead of an LLM-generated blurb. A chunk that says "It was
    founded in 1998" is unretrievable alone; with a header naming the subject it
    is not.

    `text` carries the header for embedding, `parent_text` stays clean so the
    generator never sees the synthetic prefix.
    """

    name = "contextual"

    def __init__(self, base: ChunkingStrategy, use_lead_sentence: bool = True):
        self.base = base
        self.use_lead_sentence = use_lead_sentence
        self.name = f"contextual_{base.name}"

    def _header(self, doc: Document) -> str:
        bits: list[str] = []
        title = doc.metadata.get("title")
        if title:
            bits.append(str(title))
        qtype = doc.metadata.get("query_type")
        if qtype:
            bits.append(f"[{qtype}]")
        if self.use_lead_sentence:
            sents = split_sentences(doc.text)
            if sents:
                lead = sents[0]
                bits.append(lead if len(lead) <= 160 else lead[:160])
        return " | ".join(bits)

    def chunk(self, doc: Document) -> list[Chunk]:
        header = self._header(doc)
        out: list[Chunk] = []
        for c in self.base.chunk(doc):
            body = c.text
            contextualized = f"{header}\n{body}" if header else body
            out.append(
                c.model_copy(
                    update={
                        "text": contextualized,
                        "parent_text": c.parent_text or body,
                        "strategy": self.name,
                        "chunk_id": c.chunk_id.replace(self.base.name, self.name, 1),
                        "metadata": {**c.metadata, "raw_text": body, "header": header},
                    }
                )
            )
        return out


# --------------------------------------------------------------------------
# 7. Cross-lingual aligned (decorator)
# --------------------------------------------------------------------------


class CrossLingualChunking(ChunkingStrategy):
    """Index a passage in every available language under a shared parent doc id.

    MSMARCO-XI ships every passage as aligned English/Indic pairs. Indexing them
    together lets a Hindi (or Tamil) question surface English evidence and vice
    versa; the shared `align_group` lets the fusion layer collapse the family so
    one passage cannot occupy several slots in the top-k.

    Reads translations from metadata["aligned_texts"] — a `{lang: text}` mapping —
    and falls back to the single metadata["aligned_text"] written before B6, so a
    corpus built by an older ingest still chunks correctly.

    Index size grows linearly with the number of aligned languages: 2x for
    English+Hindi, 3x for English+Hindi+Tamil. That is the cost of the +36% Hindi
    recall this decorator buys, so pass only the languages you will actually query.
    """

    name = "cross_lingual"

    def __init__(
        self,
        base: ChunkingStrategy,
        aligned_lang: str = "hi",
        aligned_langs: list[str] | tuple[str, ...] | None = None,
    ):
        self.base = base
        # Single-language callers keep using `aligned_lang`; multi-language ones
        # pass `aligned_langs`. Keeping both avoids touching every existing site.
        self.aligned_langs: tuple[str, ...] = (
            tuple(aligned_langs) if aligned_langs else (aligned_lang,)
        )
        self.aligned_lang = self.aligned_langs[0]
        self.name = f"crosslingual_{base.name}"

    def _translations(self, doc: Document) -> list[tuple[str, str]]:
        """(lang, text) pairs to index alongside the English original."""
        available: dict[str, str] = {}
        legacy = doc.metadata.get("aligned_text")
        if legacy and str(legacy).strip():
            available[self.aligned_langs[0]] = str(legacy)
        for lang, text in (doc.metadata.get("aligned_texts") or {}).items():
            if text and str(text).strip():
                available[lang] = str(text)
        return [(l, available[l]) for l in self.aligned_langs if l in available]

    def chunk(self, doc: Document) -> list[Chunk]:
        out: list[Chunk] = []
        for c in self.base.chunk(doc):
            out.append(
                c.model_copy(
                    update={
                        "strategy": self.name,
                        "metadata": {**c.metadata, "align_group": doc.doc_id},
                    }
                )
            )
        for lang, aligned in self._translations(doc):
            alt = Document(
                doc_id=f"{doc.doc_id}~{lang}",
                text=aligned,
                lang=lang,
                metadata={
                    k: v
                    for k, v in doc.metadata.items()
                    if k not in ("aligned_text", "aligned_texts")
                },
            )
            for c in self.base.chunk(alt):
                out.append(
                    c.model_copy(
                        update={
                            "strategy": self.name,
                            "lang": lang,
                            "metadata": {**c.metadata, "align_group": doc.doc_id},
                        }
                    )
                )
        return out
