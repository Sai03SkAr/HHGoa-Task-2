"""Embedding layer.

Design constraint from the latency budget: embedding runs *in-process* on ONNX.
A hosted embedding API costs 80-150ms per query, which alone would blow the
200ms core-RAG target before retrieval starts. Local ONNX is ~8ms.

Two implementations:
  FastEmbedEncoder - the real one (multilingual MiniLM, 384d)
  HashingEncoder   - deterministic, dependency-free, no download; used by unit
                     tests so the suite runs offline in under a second.
"""

from __future__ import annotations

import hashlib
import threading
from typing import Protocol, Sequence

import numpy as np

# Chosen after benchmarking (see docs/DECISIONS.md):
#   Hindi query <-> English answer passage cosine = 0.65
#   unrelated content                             = 0.10
#   warm single-query encode                      = ~8ms
# intfloat/multilingual-e5-small is NOT available in fastembed 0.8.0.
DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_DIM = 384


class Encoder(Protocol):
    dim: int

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...

    def encode_bulk(self, texts: Sequence[str], **kw) -> np.ndarray: ...


def l2_normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    if v.ndim == 1:
        n = np.linalg.norm(v)
        return v / n if n else v
    n = np.linalg.norm(v, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return v / n


class HashingEncoder:
    """Deterministic hashing encoder for tests.

    Not semantically meaningful, but stable and fast: identical text always maps
    to an identical vector, and shared tokens produce genuine overlap, which is
    enough to exercise index and fusion logic without a model download.
    """

    def __init__(self, dim: int = 64):
        self.dim = dim

    def encode_bulk(self, texts: Sequence[str], **kw) -> np.ndarray:
        return self.encode(texts)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in str(t).lower().split():
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
        return l2_normalize(out)


class FastEmbedEncoder:
    """Real ONNX encoder. Lazily loaded and thread-safe."""

    def __init__(self, model_name: str = DEFAULT_MODEL, dim: int = DEFAULT_DIM):
        self.model_name = model_name
        self.dim = dim
        self._model = None
        self._lock = threading.Lock()

    def _ensure(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed import TextEmbedding

                    self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def warmup(self) -> None:
        """Force model load + one forward pass.

        Called at server startup so the first real user query does not eat the
        one-off ~30s load and the first-inference penalty.
        """
        self.encode(["warmup"])

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Query path. Single-process on purpose.

        Multiprocessing costs ~50ms of spawn/IPC overhead, which would dwarf the
        ~8ms encode itself and blow the latency budget. Bulk indexing uses
        `encode_bulk` instead.
        """
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        model = self._ensure()
        vecs = np.array(list(model.embed(list(texts))), dtype=np.float32)
        return l2_normalize(vecs)

    def encode_bulk(
        self, texts: Sequence[str], batch_size: int = 128, parallel: int = 8
    ) -> np.ndarray:
        """Indexing path. Multiprocessing is worth it here.

        Measured on this machine (11 cores, 1200 MS MARCO passages):
            parallel=None -> 20 docs/sec
            parallel=4    -> 41 docs/sec
            parallel=8    -> 44 docs/sec
        Latency per call is irrelevant offline; total throughput is everything.
        """
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        model = self._ensure()
        texts = list(texts)
        try:
            vecs = np.array(
                list(model.embed(texts, batch_size=batch_size, parallel=parallel)),
                dtype=np.float32,
            )
        except (RuntimeError, AttributeError, ImportError) as e:
            # fastembed's parallel path uses multiprocessing "spawn", which needs an
            # importable __main__. That does not exist when running from stdin, from
            # some embedded/REPL contexts, or under certain servers - and it raises
            # rather than degrading. Throughput is worth having, but never at the
            # cost of the process failing to start, so fall back to single-process.
            import warnings

            warnings.warn(f"parallel embedding unavailable ({type(e).__name__}); using serial path")
            vecs = np.array(list(model.embed(texts, batch_size=batch_size)), dtype=np.float32)
        return l2_normalize(vecs)


def get_encoder(kind: str = "fastembed", **kw) -> Encoder:
    if kind == "hashing":
        return HashingEncoder(**kw)
    return FastEmbedEncoder(**kw)
