"""Chunking foundations: the Document input, the strategy interface, and the
text utilities every strategy shares.

Note on sentence splitting: Indic scripts terminate sentences with the danda
(U+0964) and double danda (U+0965), not a full stop. A latin-only splitter
silently produces one giant "sentence" for every Hindi passage, which quietly
destroys sentence-window and semantic chunking on exactly the half of the
corpus this task cares about. `split_sentences` handles both.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from vrag.contracts import Chunk


class Document(BaseModel):
    """A source document before chunking."""

    doc_id: str
    text: str
    lang: str = "en"
    metadata: dict[str, Any] = Field(default_factory=dict)


# Sentence terminators: latin (.!?) plus Devanagari danda / double danda.
_SENT_SPLIT = re.compile(r"(?<=[.!?।॥])\s+|\n+")
_WORD = re.compile(r"\S+")


def split_sentences(text: str) -> list[str]:
    """Split into sentences across latin and Indic punctuation."""
    if not text or not text.strip():
        return []
    parts = [s.strip() for s in _SENT_SPLIT.split(text)]
    return [p for p in parts if p]


def word_tokens(text: str) -> list[str]:
    """Whitespace tokenization.

    Deliberately not a real BPE tokenizer: chunk sizing only needs to be
    consistent and fast, and this keeps chunking dependency-free and
    deterministic across languages.
    """
    return _WORD.findall(text)


def detokenize(tokens: list[str]) -> str:
    return " ".join(tokens)


class ChunkingStrategy(ABC):
    """Every chunking strategy implements this one method."""

    name: str = "base"

    @abstractmethod
    def chunk(self, doc: Document) -> list[Chunk]:
        """Split a document into indexable chunks."""

    def chunk_corpus(self, docs: list[Document]) -> list[Chunk]:
        out: list[Chunk] = []
        for d in docs:
            out.extend(self.chunk(d))
        return out

    def _mk_id(self, doc_id: str, i: int) -> str:
        return f"{self.name}:{doc_id}:{i}"
