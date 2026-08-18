"""Two-tier query cache.

Tier 1 exact-hash: microseconds, catches literal repeats.
Tier 2 semantic:   cosine over cached query embeddings, catches paraphrases
                   ("what is a corporation" vs "define a corporation").

The semantic tier reuses the embedding already computed for retrieval, so a hit
costs one matrix multiply against a small cache matrix.
"""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Generic, TypeVar

import numpy as np

V = TypeVar("V")


def _norm_key(text: str) -> str:
    return hashlib.sha256(" ".join(str(text).lower().split()).encode("utf-8")).hexdigest()


@dataclass
class CacheEntry(Generic[V]):
    value: V
    vector: np.ndarray | None
    created_at: float


class SemanticCache(Generic[V]):
    def __init__(self, max_size: int = 512, similarity_threshold: float = 0.97, ttl_s: float = 900.0):
        self.max_size = max_size
        self.similarity_threshold = similarity_threshold
        self.ttl_s = ttl_s
        self._store: "OrderedDict[str, CacheEntry[V]]" = OrderedDict()
        self.hits_exact = 0
        self.hits_semantic = 0
        self.misses = 0

    def _evict(self) -> None:
        while len(self._store) > self.max_size:
            self._store.popitem(last=False)

    def _fresh(self, e: CacheEntry[V]) -> bool:
        return (time.time() - e.created_at) < self.ttl_s

    def get(self, query: str, vector: np.ndarray | None = None) -> tuple[V | None, str]:
        key = _norm_key(query)
        entry = self._store.get(key)
        if entry and self._fresh(entry):
            self._store.move_to_end(key)
            self.hits_exact += 1
            return entry.value, "exact"

        if vector is not None:
            live = [(k, e) for k, e in self._store.items() if e.vector is not None and self._fresh(e)]
            if live:
                mat = np.stack([e.vector for _, e in live])
                q = np.asarray(vector, dtype=np.float32)
                qn = np.linalg.norm(q) or 1.0
                mn = np.linalg.norm(mat, axis=1)
                mn[mn == 0] = 1.0
                sims = (mat @ q) / (mn * qn)
                best = int(np.argmax(sims))
                if float(sims[best]) >= self.similarity_threshold:
                    self.hits_semantic += 1
                    return live[best][1].value, "semantic"

        self.misses += 1
        return None, "miss"

    def put(self, query: str, value: V, vector: np.ndarray | None = None) -> None:
        self._store[_norm_key(query)] = CacheEntry(value=value, vector=vector, created_at=time.time())
        self._store.move_to_end(_norm_key(query))
        self._evict()

    def clear(self) -> None:
        self._store.clear()

    @property
    def stats(self) -> dict[str, float]:
        total = self.hits_exact + self.hits_semantic + self.misses
        return {
            "size": len(self._store),
            "hits_exact": self.hits_exact,
            "hits_semantic": self.hits_semantic,
            "misses": self.misses,
            "hit_rate": (self.hits_exact + self.hits_semantic) / total if total else 0.0,
        }

    def __len__(self) -> int:
        return len(self._store)
