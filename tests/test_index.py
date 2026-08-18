import numpy as np
import pytest

from vrag.contracts import Chunk
from vrag.embed.encoder import HashingEncoder, l2_normalize
from vrag.index.dense import DenseIndex
from vrag.index.hybrid import HybridRetriever, rrf_fuse
from vrag.index.lexical import BM25Index, tokenize

DOCS = [
    ("c1", "Paris is the capital city of France and a major tourist destination"),
    ("c2", "Berlin is the capital of Germany located in central Europe"),
    ("c3", "To bake bread you need flour water yeast and salt"),
    ("c4", "भारत की राजधानी नई दिल्ली है और यह एक बड़ा शहर है"),
    ("c5", "The Eiffel Tower is a wrought iron lattice tower in Paris"),
]


class TestTokenizer:
    def test_indic_words_stay_intact(self):
        # Regression: r"\w+" splits Devanagari on matras.
        assert tokenize("भारत की राजधानी") == ["भारत", "की", "राजधानी"]

    def test_tamil_and_bengali(self):
        assert tokenize("தமிழ் மொழி") == ["தமிழ்", "மொழி"]
        assert tokenize("বাংলা ভাষা") == ["বাংলা", "ভাষা"]

    def test_lowercases_latin(self):
        assert tokenize("Hello WORLD") == ["hello", "world"]


class TestBM25:
    @pytest.fixture
    def idx(self):
        return BM25Index().build([d[0] for d in DOCS], [d[1] for d in DOCS])

    def test_finds_exact_term(self, idx):
        assert idx.search("Eiffel", k=1)[0][0] == "c5"

    def test_ranks_relevant_first(self, idx):
        assert idx.search("capital of France", k=3)[0][0] == "c1"

    def test_hindi_query(self, idx):
        assert idx.search("राजधानी दिल्ली", k=1)[0][0] == "c4"

    def test_empty_index_safe(self):
        assert BM25Index().build([], []).search("anything") == []

    def test_unknown_term_returns_empty(self, idx):
        assert idx.search("zzzzqqq", k=5) == []

    def test_k_limits_results(self, idx):
        assert len(idx.search("capital", k=1)) <= 1


class TestDenseIndex:
    @pytest.fixture
    def enc(self):
        return HashingEncoder(dim=64)

    @pytest.fixture
    def idx(self, enc):
        ids = [d[0] for d in DOCS]
        return DenseIndex(dim=64).build(ids, enc.encode([d[1] for d in DOCS]))

    def test_exact_match_is_top_hit(self, enc, idx):
        res = idx.search(enc.encode([DOCS[0][1]])[0], k=1)
        assert res[0][0] == "c1" and res[0][1] > 0.99

    def test_similarity_not_distance(self, enc, idx):
        """hnswlib returns distance; we must expose similarity in [0,1]."""
        res = idx.search(enc.encode(["Paris capital France"])[0], k=5)
        assert all(0.0 <= s <= 1.0001 for _, s in res)
        assert res == sorted(res, key=lambda x: -x[1])

    def test_length_mismatch_rejected(self):
        with pytest.raises(ValueError):
            DenseIndex(dim=4).build(["a"], np.zeros((2, 4), dtype=np.float32))

    def test_k_larger_than_corpus(self, enc, idx):
        assert len(idx.search(enc.encode(["Paris"])[0], k=999)) == len(DOCS)

    def test_empty_index_safe(self):
        assert DenseIndex(dim=8).build([], np.zeros((0, 8), dtype=np.float32)).search(np.zeros(8)) == []

    def test_save_load_roundtrip(self, enc, idx, tmp_path):
        p = tmp_path / "idx"
        idx.save(p)
        loaded = DenseIndex.load(p)
        q = enc.encode(["Paris capital"])[0]
        assert [r[0] for r in loaded.search(q, k=3)] == [r[0] for r in idx.search(q, k=3)]
        assert len(loaded) == len(idx)


class TestRRF:
    def test_agreement_boosts_rank(self):
        a = [("x", 9.0), ("y", 8.0)]
        b = [("x", 1.0), ("z", 0.5)]
        fused = rrf_fuse([a, b])
        assert fused[0][0] == "x"

    def test_ignores_raw_score_scale(self):
        """RRF consumes ranks, so wildly different score scales must not matter."""
        a = [("x", 1000.0), ("y", 999.0)]
        b = [("x", 0.001), ("y", 0.0009)]
        assert [d for d, _ in rrf_fuse([a, b])] == ["x", "y"]

    def test_weights_shift_outcome(self):
        a = [("x", 1.0)]
        b = [("y", 1.0)]
        assert rrf_fuse([a, b], weights=[5.0, 1.0])[0][0] == "x"
        assert rrf_fuse([a, b], weights=[1.0, 5.0])[0][0] == "y"

    def test_empty_input(self):
        assert rrf_fuse([]) == []


class TestHybridRetriever:
    @pytest.fixture
    def retr(self):
        chunks = [Chunk(chunk_id=i, text=t, doc_id=i, strategy="test") for i, t in DOCS]
        return HybridRetriever.build(chunks, HashingEncoder(dim=64))

    def test_returns_k_results(self, retr):
        assert len(retr.retrieve("capital city", k=3).chunks) == 3

    def test_finds_relevant(self, retr):
        ids = [c.chunk.chunk_id for c in retr.retrieve("Eiffel Tower Paris", k=3).chunks]
        assert "c5" in ids

    def test_populates_timings(self, retr):
        t = retr.retrieve("capital", k=2).timings_ms
        assert "dense_search" in t and "lexical_search" in t and "fuse" in t

    def test_scores_descending(self, retr):
        cs = retr.retrieve("capital city France", k=5).chunks
        assert [c.score for c in cs] == sorted([c.score for c in cs], reverse=True)

    def test_ranks_recorded_from_both_retrievers(self, retr):
        cs = retr.retrieve("capital of France", k=5).chunks
        assert any(c.dense_rank is not None for c in cs)
        assert any(c.lexical_rank is not None for c in cs)

    def test_dense_only_mode(self):
        chunks = [Chunk(chunk_id=i, text=t) for i, t in DOCS]
        r = HybridRetriever.build(chunks, HashingEncoder(64), use_lexical=False)
        res = r.retrieve("Paris", k=2)
        assert res.chunks and res.chunks[0].source == "dense"

    def test_lexical_only_mode(self):
        chunks = [Chunk(chunk_id=i, text=t) for i, t in DOCS]
        r = HybridRetriever.build(chunks, HashingEncoder(64), use_dense=False)
        assert r.retrieve("Eiffel", k=2).chunks[0].chunk.chunk_id == "c5"

    def test_empty_corpus_safe(self):
        r = HybridRetriever.build([], HashingEncoder(64))
        assert r.retrieve("anything", k=5).chunks == []

    def test_cross_lingual_dedupe(self):
        """Aligned twins must not occupy two separate top-k slots."""
        chunks = [
            Chunk(chunk_id="en1", text="capital of India is New Delhi", metadata={"align_group": "g1"}),
            Chunk(chunk_id="hi1", text="भारत की राजधानी नई दिल्ली", metadata={"align_group": "g1"}),
            Chunk(chunk_id="other", text="unrelated content about baking bread"),
        ]
        r = HybridRetriever.build(chunks, HashingEncoder(64))
        got = [c.chunk.chunk_id for c in r.retrieve("capital of India New Delhi", k=5).chunks]
        assert len([g for g in got if g in ("en1", "hi1")]) == 1

    def test_dedupe_can_be_disabled(self):
        chunks = [
            Chunk(chunk_id="en1", text="capital of India New Delhi", metadata={"align_group": "g1"}),
            Chunk(chunk_id="hi1", text="capital of India New Delhi twin", metadata={"align_group": "g1"}),
        ]
        r = HybridRetriever.build(chunks, HashingEncoder(64), dedupe_align_groups=False)
        assert len(r.retrieve("capital India", k=5).chunks) == 2


class TestNormalize:
    def test_unit_norm(self):
        v = l2_normalize(np.array([[3.0, 4.0]]))
        assert abs(np.linalg.norm(v[0]) - 1.0) < 1e-6

    def test_zero_vector_safe(self):
        assert not np.isnan(l2_normalize(np.zeros((1, 4)))).any()


class TestBulkEncodingFallback:
    """encode_bulk must never take the process down when multiprocessing is
    unavailable (stdin, embedded contexts, restricted servers)."""

    def test_falls_back_to_serial_on_parallel_failure(self):
        from vrag.embed.encoder import FastEmbedEncoder

        class FakeModel:
            def embed(self, texts, batch_size=128, parallel=None):
                if parallel:
                    raise RuntimeError("Worker PID: 1 terminated unexpectedly with code 1")
                return [np.ones(4, dtype=np.float32) for _ in texts]

        enc = FastEmbedEncoder(dim=4)
        enc._model = FakeModel()
        with pytest.warns(UserWarning, match="parallel embedding unavailable"):
            out = enc.encode_bulk(["a", "b", "c"])
        assert out.shape == (3, 4)

    def test_empty_input_short_circuits(self):
        from vrag.embed.encoder import FastEmbedEncoder

        assert FastEmbedEncoder(dim=8).encode_bulk([]).shape == (0, 8)
