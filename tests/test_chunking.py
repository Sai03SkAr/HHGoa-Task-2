import numpy as np
import pytest

from vrag.chunking.base import Document, split_sentences, word_tokens
from vrag.chunking.strategies import (
    ContextualChunking,
    CrossLingualChunking,
    FixedSizeChunking,
    PassageNativeChunking,
    PropositionChunking,
    SemanticChunking,
    SentenceWindowChunking,
)

EN = "Paris is the capital of France. It has a population of two million. The Eiffel Tower is there. Cooking pasta requires boiling water first."
HI = "भारत की राजधानी नई दिल्ली है। यह एक बड़ा शहर है। यहाँ बहुत लोग रहते हैं।"
TA = "இந்தியாவின் தலைநகரம் புது தில்லி. இது ஒரு பெரிய நகரம். இங்கு பலர் வாழ்கின்றனர்."


def doc(text=EN, **md):
    return Document(doc_id="d1", text=text, metadata=md)


class TestTextUtils:
    def test_latin_sentence_split(self):
        assert len(split_sentences(EN)) == 4

    def test_devanagari_danda_split(self):
        # The regression that matters: a latin-only splitter returns 1 here.
        assert len(split_sentences(HI)) == 3

    def test_empty_text(self):
        assert split_sentences("") == []
        assert split_sentences("   ") == []

    def test_word_tokens(self):
        assert len(word_tokens("a b c")) == 3


class TestPassageNative:
    def test_one_chunk_per_doc(self):
        c = PassageNativeChunking().chunk(doc())
        assert len(c) == 1 and c[0].text == EN

    def test_empty_doc_yields_nothing(self):
        assert PassageNativeChunking().chunk(doc("")) == []


class TestFixedSize:
    def test_respects_size_and_overlap(self):
        d = Document(doc_id="d", text=" ".join(str(i) for i in range(100)))
        chunks = FixedSizeChunking(size=30, overlap=10).chunk(d)
        assert len(chunks) > 1
        assert all(len(word_tokens(c.text)) <= 30 for c in chunks)

    def test_overlap_actually_overlaps(self):
        d = Document(doc_id="d", text=" ".join(str(i) for i in range(100)))
        chunks = FixedSizeChunking(size=30, overlap=10).chunk(d)
        first_tail = word_tokens(chunks[0].text)[-10:]
        second_head = word_tokens(chunks[1].text)[:10]
        assert first_tail == second_head

    def test_rejects_overlap_ge_size(self):
        with pytest.raises(ValueError):
            FixedSizeChunking(size=10, overlap=10)

    def test_no_infinite_loop_on_short_doc(self):
        assert len(FixedSizeChunking(size=100, overlap=50).chunk(doc("one two"))) == 1


class TestSentenceWindow:
    def test_chunk_per_sentence(self):
        c = SentenceWindowChunking(window=1).chunk(doc())
        assert len(c) == 4

    def test_parent_is_wider_than_text(self):
        c = SentenceWindowChunking(window=1).chunk(doc())
        mid = c[1]
        assert len(mid.parent_text) > len(mid.text)
        assert mid.text in mid.parent_text

    def test_context_text_returns_parent(self):
        c = SentenceWindowChunking(window=1).chunk(doc())[1]
        assert c.context_text == c.parent_text


class FakeEncoder:
    """Deterministic encoder: sentences sharing a first letter cluster together."""

    def __call__(self, texts):
        out = []
        for t in texts:
            v = np.zeros(8, dtype=np.float32)
            v[(ord(t.strip()[0]) if t.strip() else 0) % 8] = 1.0
            out.append(v)
        return np.array(out)


class TestSemantic:
    def test_produces_chunks(self):
        c = SemanticChunking(FakeEncoder(), percentile=50).chunk(doc())
        assert len(c) >= 1
        assert all(c_.text.strip() for c_ in c)

    def test_short_doc_returns_single_chunk(self):
        c = SemanticChunking(FakeEncoder()).chunk(doc("Only one sentence here."))
        assert len(c) == 1

    def test_respects_max_tokens(self):
        long_doc = Document(doc_id="d", text=" ".join(f"Sentence number {i} here." for i in range(60)))
        c = SemanticChunking(FakeEncoder(), percentile=1, max_tokens=50).chunk(long_doc)
        assert all(len(word_tokens(x.text)) <= 60 for x in c)

    def test_no_text_lost(self):
        c = SemanticChunking(FakeEncoder(), percentile=50).chunk(doc())
        joined = " ".join(x.text for x in c)
        assert "Eiffel" in joined and "Paris" in joined


class TestProposition:
    def test_splits_conjunctions(self):
        d = doc("The company was founded in 1998 and it later grew very rapidly.")
        c = PropositionChunking(min_words=3).chunk(d)
        assert len(c) == 2

    def test_short_fragments_merged(self):
        d = doc("He ran and hid.")
        c = PropositionChunking(min_words=4).chunk(d)
        assert len(c) == 1

    def test_merge_preserves_original_wording(self):
        """Regression: merging a too-short fragment must restore the separator,
        not silently drop it and corrupt the passage."""
        text = "The company was founded in 1998 and it grew."
        c = PropositionChunking(min_words=4).chunk(doc(text))
        assert len(c) == 1
        assert c[0].text == text

    def test_semicolon_split(self):
        c = PropositionChunking(min_words=2).chunk(doc("Water boils at 100C; ice melts at 0C."))
        assert len(c) == 2

    def test_parent_is_full_passage(self):
        c = PropositionChunking().chunk(doc())
        assert all(x.parent_text == EN for x in c)


class TestContextual:
    def test_header_prepended_to_text(self):
        c = ContextualChunking(SentenceWindowChunking(1)).chunk(doc(title="France Facts", query_type="LOCATION"))
        assert "France Facts" in c[2].text
        assert "LOCATION" in c[2].text

    def test_raw_text_preserved_in_metadata(self):
        c = ContextualChunking(SentenceWindowChunking(1)).chunk(doc(title="T"))
        assert c[0].metadata["raw_text"] in EN

    def test_composes_over_any_base(self):
        for base in (PassageNativeChunking(), FixedSizeChunking(20, 5), PropositionChunking()):
            out = ContextualChunking(base).chunk(doc(title="T"))
            assert out and all("T" in x.text for x in out)

    def test_no_metadata_still_works(self):
        c = ContextualChunking(PassageNativeChunking(), use_lead_sentence=False).chunk(doc())
        assert c[0].text == EN


class TestCrossLingual:
    def test_indexes_both_languages(self):
        d = Document(doc_id="d1", text=EN, lang="en", metadata={"aligned_text": HI})
        c = CrossLingualChunking(PassageNativeChunking()).chunk(d)
        assert len(c) == 2
        assert {x.lang for x in c} == {"en", "hi"}

    def test_shared_align_group(self):
        d = Document(doc_id="d1", text=EN, metadata={"aligned_text": HI})
        c = CrossLingualChunking(PassageNativeChunking()).chunk(d)
        assert {x.metadata["align_group"] for x in c} == {"d1"}

    def test_missing_alignment_degrades_gracefully(self):
        c = CrossLingualChunking(PassageNativeChunking()).chunk(doc())
        assert len(c) == 1


class TestCrossLingualMultiLanguage:
    """B6: the decorator indexes N aligned languages, not just Hindi."""

    def test_indexes_three_languages(self):
        d = Document(doc_id="d1", text=EN, lang="en",
                     metadata={"aligned_texts": {"hi": HI, "ta": TA}})
        c = CrossLingualChunking(
            PassageNativeChunking(), aligned_langs=["hi", "ta"]
        ).chunk(d)
        assert {x.lang for x in c} == {"en", "hi", "ta"}
        # One family, so fusion can still collapse it to a single top-k slot.
        assert {x.metadata["align_group"] for x in c} == {"d1"}

    def test_only_requested_languages_are_indexed(self):
        """Index size scales linearly with aligned languages, so indexing one the
        eval never queries is pure cost."""
        d = Document(doc_id="d1", text=EN,
                     metadata={"aligned_texts": {"hi": HI, "ta": TA}})
        c = CrossLingualChunking(PassageNativeChunking(), aligned_langs=["ta"]).chunk(d)
        assert {x.lang for x in c} == {"en", "ta"}

    def test_legacy_aligned_text_still_works(self):
        """Corpora built before B6 have `aligned_text` and no `aligned_texts`.
        Reading only the new key would silently drop the Hindi half of the index
        and quietly undo the +36% Hindi recall the decorator exists for."""
        d = Document(doc_id="d1", text=EN, metadata={"aligned_text": HI})
        c = CrossLingualChunking(PassageNativeChunking()).chunk(d)
        assert {x.lang for x in c} == {"en", "hi"}

    def test_missing_language_is_skipped_not_faked(self):
        d = Document(doc_id="d1", text=EN, metadata={"aligned_texts": {"hi": HI}})
        c = CrossLingualChunking(
            PassageNativeChunking(), aligned_langs=["hi", "ta"]
        ).chunk(d)
        assert {x.lang for x in c} == {"en", "hi"}

    def test_tamil_survives_sentence_splitting(self):
        """Tamil ends sentences with '.', not the danda, but shares the Indic block.
        A splitter that assumed danda-or-nothing would return one giant sentence."""
        d = Document(doc_id="d1", text=TA, lang="ta")
        assert len(split_sentences(TA)) >= 2
        assert CrossLingualChunking(SentenceWindowChunking(1)).chunk(d)


class TestAllStrategiesShareInvariants:
    """Contract every strategy must satisfy, so the bake-off compares like with like."""

    def strategies(self):
        return [
            PassageNativeChunking(),
            FixedSizeChunking(50, 10),
            SentenceWindowChunking(2),
            SemanticChunking(FakeEncoder()),
            PropositionChunking(),
            ContextualChunking(SentenceWindowChunking(1)),
            CrossLingualChunking(PassageNativeChunking()),
        ]

    def test_unique_chunk_ids(self):
        for s in self.strategies():
            ids = [c.chunk_id for c in s.chunk(doc(title="T"))]
            assert len(ids) == len(set(ids)), f"{s.name} produced duplicate ids"

    def test_no_empty_chunks(self):
        for s in self.strategies():
            assert all(c.text.strip() for c in s.chunk(doc(title="T"))), s.name

    def test_empty_doc_never_crashes(self):
        for s in self.strategies():
            assert s.chunk(Document(doc_id="e", text="")) == [], s.name

    def test_doc_id_propagated(self):
        for s in self.strategies():
            for c in s.chunk(doc(title="T")):
                assert c.doc_id.startswith("d1"), s.name

    def test_handles_hindi(self):
        for s in self.strategies():
            out = s.chunk(Document(doc_id="h", text=HI, lang="hi"))
            assert out, f"{s.name} produced nothing for Hindi"
