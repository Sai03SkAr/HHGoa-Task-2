"""Hybrid retrieval: dense + BM25 fused with Reciprocal Rank Fusion.

Why RRF and not a cross-encoder reranker: a cross-encoder costs 30-80ms on the
hot path, which is a third of the entire core-RAG budget. RRF is O(k), runs in
microseconds, needs no model, and recovers most of the quality by combining two
retrievers that fail in uncorrelated ways (dense misses rare proper nouns; BM25
misses paraphrase).

RRF also sidesteps score normalization entirely - it consumes ranks, so cosine
similarities and BM25 scores never have to be made commensurable.
"""

from __future__ import annotations

import time
from typing import Iterable

import numpy as np

from vrag.contracts import Chunk, RetrievalResult, RetrievedChunk
from vrag.index.dense import DenseIndex
from vrag.index.lexical import BM25Index


def rrf_fuse(
    rankings: Iterable[list[tuple[str, float]]],
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score(d) = sum_i w_i / (k + rank_i(d))."""
    ranked = list(rankings)
    if weights is None:
        weights = [1.0] * len(ranked)
    scores: dict[str, float] = {}
    for w, ranking in zip(weights, ranked):
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + w / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


class HybridRetriever:
    """Dense + lexical retrieval over one chunked corpus."""

    def __init__(
        self,
        chunks: list[Chunk],
        dense: DenseIndex | None = None,
        lexical: BM25Index | None = None,
        encoder=None,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        lexical_weight: float = 1.0,
        dedupe_align_groups: bool = True,
        anchor: DenseIndex | None = None,
        anchor_lang: str = "en",
    ):
        self.by_id: dict[str, Chunk] = {c.chunk_id: c for c in chunks}
        self.dense = dense
        self.lexical = lexical
        self.encoder = encoder
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.lexical_weight = lexical_weight
        self.dedupe_align_groups = dedupe_align_groups
        # Anchor-language-only view of the same corpus, used for the abstention
        # decision rather than for ranking. See RetrievalResult.anchor_dense_score.
        self.anchor = anchor
        self.anchor_lang = anchor_lang
        self.strategy = chunks[0].strategy if chunks else ""

    @classmethod
    def build(
        cls,
        chunks: list[Chunk],
        encoder,
        use_dense: bool = True,
        use_lexical: bool = True,
        anchor_lang: str = "en",
        build_anchor: bool = True,
        **kw,
    ) -> "HybridRetriever":
        ids = [c.chunk_id for c in chunks]
        texts = [c.text for c in chunks]
        dense = None
        lexical = None
        anchor = None
        if use_dense and chunks:
            # Bulk path: multiprocessing throughput, not per-call latency.
            vecs = encoder.encode_bulk(texts) if hasattr(encoder, "encode_bulk") else encoder.encode(texts)
            dense = DenseIndex(dim=vecs.shape[1]).build(ids, vecs)
            if build_anchor:
                # Reuses the vectors already computed above - the anchor index
                # costs no extra encoding, only a second HNSW graph over the
                # anchor-language subset (~1/3 of chunks when indexing en+hi+ta,
                # a few MB against the encoder's 795 MB). Skipped entirely when
                # the corpus is single-language, where it would duplicate `dense`.
                keep = [i for i, c in enumerate(chunks) if c.lang == anchor_lang]
                if keep and len(keep) < len(chunks):
                    anchor = DenseIndex(dim=vecs.shape[1]).build(
                        [ids[i] for i in keep], vecs[keep]
                    )
        if use_lexical and chunks:
            lexical = BM25Index().build(ids, texts)
        return cls(
            chunks, dense=dense, lexical=lexical, encoder=encoder,
            anchor=anchor, anchor_lang=anchor_lang, **kw
        )

    def _dedupe(self, ranked: list[tuple[str, float]]) -> list[tuple[str, float]]:
        """Collapse cross-lingual twins so one passage can't hold two top-k slots."""
        if not self.dedupe_align_groups:
            return ranked
        seen: set[str] = set()
        out: list[tuple[str, float]] = []
        for cid, score in ranked:
            chunk = self.by_id.get(cid)
            group = (chunk.metadata.get("align_group") if chunk else None) or cid
            if group in seen:
                continue
            seen.add(group)
            out.append((cid, score))
        return out

    def retrieve(
        self, query: str, k: int = 5, candidate_k: int = 30, qvec: np.ndarray | None = None
    ) -> RetrievalResult:
        timings: dict[str, float] = {}
        rankings: list[list[tuple[str, float]]] = []
        weights: list[float] = []
        dense_rank_of: dict[str, int] = {}
        lex_rank_of: dict[str, int] = {}
        dense_score_of: dict[str, float] = {}
        lex_score_of: dict[str, float] = {}

        if self.dense is not None:
            t0 = time.perf_counter()
            if qvec is None:
                qvec = self.encoder.encode([query])[0]
                timings["embed"] = (time.perf_counter() - t0) * 1000
                t0 = time.perf_counter()
            dr = self.dense.search(qvec, k=candidate_k)
            timings["dense_search"] = (time.perf_counter() - t0) * 1000
            dense_rank_of = {cid: i + 1 for i, (cid, _) in enumerate(dr)}
            dense_score_of = {cid: sc for cid, sc in dr}
            rankings.append(dr)
            weights.append(self.dense_weight)

        if self.lexical is not None:
            t0 = time.perf_counter()
            lr = self.lexical.search(query, k=candidate_k)
            timings["lexical_search"] = (time.perf_counter() - t0) * 1000
            lex_rank_of = {cid: i + 1 for i, (cid, _) in enumerate(lr)}
            lex_score_of = {cid: sc for cid, sc in lr}
            rankings.append(lr)
            weights.append(self.lexical_weight)

        # Anchor-language similarity, for the abstention decision only - it never
        # touches ranking. One extra k=1 HNSW probe against a third of the corpus,
        # measured at well under a millisecond.
        anchor_score: float | None = None
        if self.anchor is not None and qvec is not None:
            t0 = time.perf_counter()
            hit = self.anchor.search(qvec, k=1)
            anchor_score = hit[0][1] if hit else 0.0
            timings["anchor_search"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        fused = rrf_fuse(rankings, k=self.rrf_k, weights=weights) if rankings else []
        fused = self._dedupe(fused)[:k]
        timings["fuse"] = (time.perf_counter() - t0) * 1000

        out = [
            RetrievedChunk(
                chunk=self.by_id[cid],
                score=score,
                dense_score=dense_score_of.get(cid),
                lexical_score=lex_score_of.get(cid),
                dense_rank=dense_rank_of.get(cid),
                lexical_rank=lex_rank_of.get(cid),
                source="hybrid" if len(rankings) > 1 else ("dense" if self.dense else "lexical"),
            )
            for cid, score in fused
            if cid in self.by_id
        ]
        return RetrievalResult(
            chunks=out, query=query, strategy=self.strategy, timings_ms=timings,
            anchor_dense_score=anchor_score,
        )
