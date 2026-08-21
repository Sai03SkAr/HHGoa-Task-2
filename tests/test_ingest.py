"""Tests for corpus loading.

The behaviour under test is a deployment constraint, not a convenience.
`load_corpus` used to read all 59,351 documents (a 175 MB JSONL) and let the
caller slice, so the server's peak RSS was ~1.5 GB whether `MAX_DOCS` was 250 or
4,000 - flat in corpus size, because the corpus was never what dominated. That
put every small free-tier instance out of reach for a reason that had nothing to
do with the index. Measurements: `bench_results/MEMORY.md`.
"""

import json

import pytest

from vrag.chunking.base import Document
from vrag.data.ingest import EvalQuery, load_corpus, save_corpus


@pytest.fixture
def corpus(tmp_path):
    docs = [
        Document(doc_id=f"p{i}", text=f"passage number {i}", metadata={"aligned_texts": {"hi": f"अनुच्छेद {i}"}})
        for i in range(10)
    ]
    queries = [
        EvalQuery(
            query_id=f"q{i}", query_en=f"question {i}", query_hi=f"प्रश्न {i}",
            answer_en=f"answer {i}", answer_hi=f"उत्तर {i}",
            query_type="DESCRIPTION", relevant_doc_ids=[f"p{i}"],
        )
        for i in range(4)
    ]
    save_corpus(docs, queries, tmp_path)
    return tmp_path


class TestRoundTrip:
    def test_loads_everything_by_default(self, corpus):
        docs, queries = load_corpus(corpus)
        assert len(docs) == 10
        assert len(queries) == 4

    def test_preserves_document_fields(self, corpus):
        docs, _ = load_corpus(corpus)
        assert docs[3].doc_id == "p3"
        assert docs[3].text == "passage number 3"
        assert docs[3].metadata["aligned_texts"]["hi"] == "अनुच्छेद 3"

    def test_preserves_query_fields(self, corpus):
        _, queries = load_corpus(corpus)
        assert queries[2].query_id == "q2"
        assert queries[2].query_hi == "प्रश्न 2"
        assert queries[2].relevant_doc_ids == ["p2"]


class TestMaxDocs:
    def test_max_docs_truncates(self, corpus):
        docs, _ = load_corpus(corpus, max_docs=3)
        assert len(docs) == 3

    def test_truncation_is_a_prefix(self, corpus):
        """Every caller previously did `docs[:max_docs]`. If early stopping
        returned a different subset, every published retrieval number would
        silently stop describing the shipped index."""
        full, _ = load_corpus(corpus)
        limited, _ = load_corpus(corpus, max_docs=4)
        assert [d.doc_id for d in limited] == [d.doc_id for d in full[:4]]

    def test_max_docs_larger_than_corpus_is_harmless(self, corpus):
        docs, _ = load_corpus(corpus, max_docs=9999)
        assert len(docs) == 10

    def test_max_docs_zero_returns_nothing(self, corpus):
        docs, _ = load_corpus(corpus, max_docs=0)
        assert docs == []

    def test_max_docs_does_not_truncate_queries(self, corpus):
        """The two limits are independent; the benchmarks slice documents while
        still scoring against the full query set."""
        _, queries = load_corpus(corpus, max_docs=1)
        assert len(queries) == 4


class TestLoadQueries:
    def test_queries_can_be_skipped(self, corpus):
        """The server never uses the eval queries - only the benchmarks do."""
        docs, queries = load_corpus(corpus, load_queries=False)
        assert queries == []
        assert len(docs) == 10


class TestRobustness:
    def test_blank_lines_are_ignored(self, tmp_path):
        (tmp_path / "docs.jsonl").write_text(
            json.dumps({"doc_id": "a", "text": "x"}) + "\n\n   \n"
            + json.dumps({"doc_id": "b", "text": "y"}) + "\n",
            encoding="utf-8",
        )
        (tmp_path / "queries.jsonl").write_text("", encoding="utf-8")
        docs, queries = load_corpus(tmp_path)
        assert [d.doc_id for d in docs] == ["a", "b"]
        assert queries == []

    def test_blank_lines_do_not_consume_the_limit(self, tmp_path):
        """A naive `for line in fh` counter that increments before the blank
        check would return fewer documents than asked for."""
        (tmp_path / "docs.jsonl").write_text(
            "\n".join(["", json.dumps({"doc_id": "a", "text": "x"}), "",
                       json.dumps({"doc_id": "b", "text": "y"}), ""]) + "\n",
            encoding="utf-8",
        )
        (tmp_path / "queries.jsonl").write_text("", encoding="utf-8")
        docs, _ = load_corpus(tmp_path, max_docs=2)
        assert [d.doc_id for d in docs] == ["a", "b"]
