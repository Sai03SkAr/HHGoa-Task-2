"""Build a working corpus + labelled eval set from MSMARCO-XI.

The dataset ships `passages.is_selected` — a binary relevance judgment for every
(query, passage) pair. That is the single most valuable thing in this task: it lets
the chunking bake-off be *measured* (Recall@k / MRR / nDCG) instead of asserted.
This module's job is to preserve those labels through ingestion.

Each row gives us:
  query        - the Indic (Hindi) question        -> voice query, Indic side
  Eng_Query    - the same question in English      -> voice query, English side
  Answer/Eng_Answer - gold answer strings          -> answer-quality scoring
  passages.English_passages    - candidate passages
  passages.Translated_passages - the aligned Indic versions
  passages.is_selected         - 1 for the relevant passage(s)  <-- the labels
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from vrag.chunking.base import Document

DEFAULT_PARQUET = "data/raw/validation/hinval.parquet"


@dataclass
class EvalQuery:
    """One labelled query for retrieval evaluation."""

    query_id: str
    query_en: str
    query_hi: str
    answer_en: str
    answer_hi: str
    query_type: str
    # doc_ids of passages marked is_selected=1
    relevant_doc_ids: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "query_id": self.query_id,
            "query_en": self.query_en,
            "query_hi": self.query_hi,
            "answer_en": self.answer_en,
            "answer_hi": self.answer_hi,
            "query_type": self.query_type,
            "relevant_doc_ids": self.relevant_doc_ids,
        }

    @staticmethod
    def from_json(d: dict) -> "EvalQuery":
        return EvalQuery(**d)


def _clean(s: object) -> str:
    """MS MARCO queries carry stray leading punctuation, e.g. '. what is a corporation?'"""
    text = str(s or "").strip()
    while text[:1] in {".", ",", ";", ":", "-"}:
        text = text[1:].lstrip()
    return text


def iter_rows(parquet_path: str | Path, limit: int | None = None) -> Iterator[dict]:
    """Stream parquet row-group by row-group so we never hold 462MB in RAM."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(parquet_path))
    seen = 0
    for batch in pf.iter_batches(batch_size=512):
        for row in batch.to_pylist():
            yield row
            seen += 1
            if limit is not None and seen >= limit:
                return


def build_corpus(
    parquet_path: str | Path = DEFAULT_PARQUET,
    max_queries: int = 5000,
    out_dir: str | Path = "data/corpus",
) -> tuple[list[Document], list[EvalQuery]]:
    """Produce deduplicated documents + labelled eval queries.

    Passages are deduplicated by text: MS MARCO reuses passages across queries, and
    indexing duplicates would both inflate the index and corrupt recall metrics.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    docs_by_text: dict[str, Document] = {}
    eval_queries: list[EvalQuery] = []

    for row in iter_rows(parquet_path, limit=max_queries):
        passages = row.get("passages") or {}
        eng = passages.get("English_passages") or []
        trans = passages.get("Translated_passages") or []
        selected = passages.get("is_selected") or []
        qid = str(row.get("query_id", len(eval_queries)))

        relevant: list[str] = []
        for i, p_en in enumerate(eng):
            p_en = str(p_en or "").strip()
            if not p_en:
                continue
            if p_en in docs_by_text:
                doc = docs_by_text[p_en]
            else:
                doc_id = f"p{len(docs_by_text)}"
                aligned = str(trans[i]).strip() if i < len(trans) and trans[i] else ""
                doc = Document(
                    doc_id=doc_id,
                    text=p_en,
                    lang="en",
                    metadata={
                        "aligned_text": aligned,
                        "query_type": row.get("query_type", ""),
                        "source_query_id": qid,
                    },
                )
                docs_by_text[p_en] = doc
            if i < len(selected) and int(selected[i] or 0) == 1:
                relevant.append(doc.doc_id)

        # A query with no positive label cannot score retrieval; keep it out of eval.
        if not relevant:
            continue

        eval_queries.append(
            EvalQuery(
                query_id=qid,
                query_en=_clean(row.get("Eng_Query")),
                query_hi=_clean(row.get("query")),
                answer_en=str(row.get("Eng_Answer") or "").strip(),
                answer_hi=str(row.get("Answer") or "").strip(),
                query_type=str(row.get("query_type") or ""),
                relevant_doc_ids=relevant,
            )
        )

    docs = list(docs_by_text.values())
    save_corpus(docs, eval_queries, out_dir)
    return docs, eval_queries


def save_corpus(docs: list[Document], queries: list[EvalQuery], out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "docs.jsonl", "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d.model_dump(), ensure_ascii=False) + "\n")
    with open(out_dir / "queries.jsonl", "w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q.to_json(), ensure_ascii=False) + "\n")


def load_corpus(out_dir: str | Path = "data/corpus") -> tuple[list[Document], list[EvalQuery]]:
    out_dir = Path(out_dir)
    docs = [
        Document(**json.loads(line))
        for line in (out_dir / "docs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    queries = [
        EvalQuery.from_json(json.loads(line))
        for line in (out_dir / "queries.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return docs, queries


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default=DEFAULT_PARQUET)
    ap.add_argument("--max-queries", type=int, default=5000)
    ap.add_argument("--out", default="data/corpus")
    a = ap.parse_args()
    docs, qs = build_corpus(a.parquet, a.max_queries, a.out)
    print(f"docs={len(docs)}  eval_queries={len(qs)}")
    if qs:
        print(f"avg relevant/query={sum(len(q.relevant_doc_ids) for q in qs)/len(qs):.2f}")
