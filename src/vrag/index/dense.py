"""In-process HNSW dense index.

Deliberately embedded rather than a hosted vector DB. A network hop to
Pinecone/Qdrant Cloud costs 20-100ms; hnswlib in the app's own address space
answers in 1-3ms. HNSW *is* the vector database here, in the same sense that
SQLite is a database - it just runs in-process.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from vrag.embed.encoder import l2_normalize


class DenseIndex:
    def __init__(self, dim: int, space: str = "cosine"):
        self.dim = dim
        self.space = space
        self._index = None
        self.ids: list[str] = []

    def build(
        self,
        ids: list[str],
        vectors: np.ndarray,
        ef_construction: int = 200,
        M: int = 16,
        ef_search: int = 64,
    ) -> "DenseIndex":
        import hnswlib

        vectors = l2_normalize(np.asarray(vectors, dtype=np.float32))
        n = len(ids)
        if n != vectors.shape[0]:
            raise ValueError(f"ids ({n}) and vectors ({vectors.shape[0]}) length mismatch")
        self.ids = list(ids)
        idx = hnswlib.Index(space=self.space, dim=self.dim)
        idx.init_index(max_elements=max(n, 1), ef_construction=ef_construction, M=M)
        if n:
            idx.add_items(vectors, np.arange(n))
        idx.set_ef(max(ef_search, 1))
        self._index = idx
        return self

    def set_ef(self, ef: int) -> None:
        """Recall/latency dial: higher ef = better recall, slower query."""
        if self._index is not None:
            self._index.set_ef(ef)

    def search(self, qvec: np.ndarray, k: int = 10) -> list[tuple[str, float]]:
        if self._index is None or not self.ids:
            return []
        q = l2_normalize(np.asarray(qvec, dtype=np.float32).reshape(1, -1))
        k = min(k, len(self.ids))
        labels, distances = self._index.knn_query(q, k=k)
        # hnswlib cosine space returns distance = 1 - cosine_similarity.
        return [(self.ids[int(i)], float(1.0 - d)) for i, d in zip(labels[0], distances[0])]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._index.save_index(str(path.with_suffix(".hnsw")))
        with open(path.with_suffix(".meta"), "wb") as f:
            pickle.dump({"ids": self.ids, "dim": self.dim, "space": self.space}, f)

    @classmethod
    def load(cls, path: str | Path, ef_search: int = 64) -> "DenseIndex":
        import hnswlib

        path = Path(path)
        with open(path.with_suffix(".meta"), "rb") as f:
            meta = pickle.load(f)
        obj = cls(dim=meta["dim"], space=meta["space"])
        obj.ids = meta["ids"]
        idx = hnswlib.Index(space=obj.space, dim=obj.dim)
        idx.load_index(str(path.with_suffix(".hnsw")), max_elements=max(len(obj.ids), 1))
        idx.set_ef(ef_search)
        obj._index = idx
        return obj

    def __len__(self) -> int:
        return len(self.ids)
