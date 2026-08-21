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

# MSMARCO-XI ships one validation parquet per language, all derived from the same
# English MS MARCO rows. That shared origin is what makes merging possible: the
# English passage text is identical across files, so it doubles as the join key.
LANG_PARQUETS: dict[str, str] = {
    "hi": "data/raw/validation/hinval.parquet",
    "mr": "data/raw/validation/marval.parquet",
    "ta": "data/raw/validation/tamval.parquet",
}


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
    # Indic phrasings beyond Hindi, keyed by language code. `query_hi` stays as its
    # own field so every existing caller and every corpus file written before B6
    # keeps working unchanged.
    queries_by_lang: dict[str, str] = field(default_factory=dict)
    answers_by_lang: dict[str, str] = field(default_factory=dict)

    def query_in(self, lang: str) -> str:
        """Phrasing in `lang`, or '' if this query was not translated into it."""
        if lang == "en":
            return self.query_en
        if lang == "hi":
            return self.query_hi or self.queries_by_lang.get("hi", "")
        return self.queries_by_lang.get(lang, "")

    def to_json(self) -> dict:
        return {
            "query_id": self.query_id,
            "query_en": self.query_en,
            "query_hi": self.query_hi,
            "answer_en": self.answer_en,
            "answer_hi": self.answer_hi,
            "query_type": self.query_type,
            "relevant_doc_ids": self.relevant_doc_ids,
            "queries_by_lang": self.queries_by_lang,
            "answers_by_lang": self.answers_by_lang,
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
    extra_langs: list[str] | None = None,
    primary_lang: str = "hi",
) -> tuple[list[Document], list[EvalQuery]]:
    """Produce deduplicated documents + labelled eval queries.

    Passages are deduplicated by text: MS MARCO reuses passages across queries, and
    indexing duplicates would both inflate the index and corrupt recall metrics.

    `extra_langs` merges additional MSMARCO-XI language files into the SAME
    documents rather than producing a second corpus. Every language file is a
    translation of the same English rows, so the English passage text joins them
    exactly — no alignment heuristics and no duplicate English documents.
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
                        # `aligned_text` is the primary (Hindi) translation and is
                        # what CrossLingualChunking has always read. `aligned_texts`
                        # is the multi-language superset added in B6; the singular
                        # key stays so nothing that predates it has to change.
                        "aligned_text": aligned,
                        "aligned_texts": {primary_lang: aligned} if aligned else {},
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

    for lang in extra_langs or []:
        merge_language(docs_by_text, eval_queries, lang, max_queries=max_queries)

    docs = list(docs_by_text.values())
    save_corpus(docs, eval_queries, out_dir)
    return docs, eval_queries


def merge_language(
    docs_by_text: dict[str, Document],
    eval_queries: list[EvalQuery],
    lang: str,
    parquet_path: str | Path | None = None,
    max_queries: int | None = None,
) -> dict[str, int]:
    """Attach one more language's translations to an already-built corpus.

    Joins on English passage text for documents and on `query_id` for queries.
    Both are exact keys, so a row that fails to join is genuinely absent from the
    other file rather than mismatched — which is why the returned coverage counts
    are worth printing instead of assuming 100%.

    Mutates `docs_by_text` and `eval_queries` in place. Returns coverage stats.
    """
    path = Path(parquet_path or LANG_PARQUETS.get(lang, ""))
    if not path or not path.exists():
        raise FileNotFoundError(
            f"No parquet for language {lang!r} at {path}. "
            f"Known languages: {sorted(LANG_PARQUETS)}"
        )

    queries_by_id = {q.query_id: q for q in eval_queries}
    stats = {"rows": 0, "docs_matched": 0, "queries_matched": 0}

    for row in iter_rows(path, limit=max_queries):
        stats["rows"] += 1
        passages = row.get("passages") or {}
        eng = passages.get("English_passages") or []
        trans = passages.get("Translated_passages") or []
        for i, p_en in enumerate(eng):
            doc = docs_by_text.get(str(p_en or "").strip())
            if doc is None:
                continue
            aligned = str(trans[i]).strip() if i < len(trans) and trans[i] else ""
            if not aligned:
                continue
            # `metadata` is a plain dict on a pydantic model, so mutate the nested
            # dict explicitly rather than relying on assignment to propagate.
            doc.metadata.setdefault("aligned_texts", {})[lang] = aligned
            stats["docs_matched"] += 1

        q = queries_by_id.get(str(row.get("query_id", "")))
        if q is not None:
            q_text = _clean(row.get("query"))
            if q_text:
                q.queries_by_lang[lang] = q_text
                stats["queries_matched"] += 1
            a_text = str(row.get("Answer") or "").strip()
            if a_text:
                q.answers_by_lang[lang] = a_text

    return stats


def save_corpus(docs: list[Document], queries: list[EvalQuery], out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "docs.jsonl", "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d.model_dump(), ensure_ascii=False) + "\n")
    with open(out_dir / "queries.jsonl", "w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q.to_json(), ensure_ascii=False) + "\n")


def _stream_jsonl(path: Path, build, limit: int | None):
    """Parse a JSONL file one line at a time, stopping at `limit` rows.

    The obvious `read_text().splitlines()` costs three simultaneous copies of the
    file - the decoded string, the list of lines, and the parsed objects - and
    pays all three even when the caller wants the first 250 rows. `docs.jsonl` is
    175 MB, so that mattered a great deal; see `load_corpus`.
    """
    out = []
    if limit is not None and limit <= 0:
        return out
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            out.append(build(json.loads(line)))
            if limit is not None and len(out) >= limit:
                break
    return out


def load_corpus(
    out_dir: str | Path = "data/corpus",
    *,
    max_docs: int | None = None,
    load_queries: bool = True,
) -> tuple[list[Document], list[EvalQuery]]:
    """Load the built corpus.

    `max_docs` stops reading after N documents instead of materialising all
    59,351 and letting the caller slice. This is what makes the service
    deployable on a small instance: the server only ever indexes `MAX_DOCS`
    documents, but it used to parse the entire 175 MB file first, so peak RSS
    was ~1.5 GB whether it wanted 250 documents or 4,000 - flat in corpus size,
    because the corpus was never what dominated. Measured in
    `bench_results/memory.json` via `scripts/measure_memory.py`.

    The truncation is a prefix, exactly matching the `docs[:max_docs]` that every
    caller previously applied, so the indexed document set - and therefore every
    published retrieval number - is unchanged.

    `load_queries=False` skips `queries.jsonl` entirely. The server never uses
    the eval queries; only the benchmarks do.
    """
    out_dir = Path(out_dir)
    docs = _stream_jsonl(out_dir / "docs.jsonl", lambda o: Document(**o), max_docs)
    queries = _stream_jsonl(
        out_dir / "queries.jsonl", EvalQuery.from_json, None if load_queries else 0
    )
    return docs, queries


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default=DEFAULT_PARQUET)
    ap.add_argument("--max-queries", type=int, default=5000)
    ap.add_argument("--out", default="data/corpus")
    ap.add_argument(
        "--extra-langs",
        default="",
        help=f"comma-separated extra languages to merge in, from {sorted(LANG_PARQUETS)}",
    )
    a = ap.parse_args()
    extra = [s.strip() for s in a.extra_langs.split(",") if s.strip()]
    docs, qs = build_corpus(a.parquet, a.max_queries, a.out, extra_langs=extra)
    print(f"docs={len(docs)}  eval_queries={len(qs)}")
    if qs:
        print(f"avg relevant/query={sum(len(q.relevant_doc_ids) for q in qs)/len(qs):.2f}")
    for lang in extra:
        n_docs = sum(1 for d in docs if d.metadata.get("aligned_texts", {}).get(lang))
        n_qs = sum(1 for q in qs if q.queries_by_lang.get(lang))
        print(f"  {lang}: {n_docs}/{len(docs)} docs translated, {n_qs}/{len(qs)} queries translated")
