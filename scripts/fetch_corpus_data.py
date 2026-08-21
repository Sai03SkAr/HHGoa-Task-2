"""Download MSMARCO-XI language shards and link them into data/raw/validation/.

The parquet files live in the HuggingFace cache and are *symlinked* into the repo,
so `data/raw/validation/*.parquet` are 150-byte links to an absolute path under
~/.cache/huggingface. That keeps 460MB files out of git, but it also means a fresh
clone - or an unzipped copy on another machine - has links pointing at a cache that
does not exist there. This script recreates them.

    python scripts/fetch_corpus_data.py            # Hindi (the default corpus)
    python scripts/fetch_corpus_data.py hi ta      # Hindi + Tamil (B6)

Then rebuild the corpus:

    PYTHONPATH=src python -m vrag.data.ingest --max-queries 6000 --extra-langs ta

Downloads are ~460-500MB per language and are cached, so re-running is cheap.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ID = "ai4bharat/MSMARCO-XI"

# Language code -> filename inside the dataset repo.
SHARDS = {
    "hi": "validation/hinval.parquet",
    "mr": "validation/marval.parquet",
    "ta": "validation/tamval.parquet",
}

DEST_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "validation"


def fetch(lang: str) -> Path:
    from huggingface_hub import hf_hub_download

    if lang not in SHARDS:
        raise SystemExit(f"unknown language {lang!r}; known: {sorted(SHARDS)}")

    filename = SHARDS[lang]
    print(f"[{lang}] downloading {filename} (cached if already present)...", flush=True)
    cached = Path(hf_hub_download(repo_id=REPO_ID, filename=filename, repo_type="dataset"))

    DEST_DIR.mkdir(parents=True, exist_ok=True)
    link = DEST_DIR / Path(filename).name
    # Replace unconditionally: an existing link is most likely a stale one pointing
    # at another machine's cache, which is the whole reason this script exists.
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(cached)
    print(f"[{lang}] linked {link.relative_to(DEST_DIR.parent.parent.parent)} -> {cached}")
    return link


def main() -> None:
    langs = sys.argv[1:] or ["hi"]
    for lang in langs:
        fetch(lang)
    print("\ndone. Rebuild the corpus with:")
    extra = [l for l in langs if l != "hi"]
    flag = f" --extra-langs {','.join(extra)}" if extra else ""
    print(f"  PYTHONPATH=src python -m vrag.data.ingest --max-queries 6000{flag}")


if __name__ == "__main__":
    main()
