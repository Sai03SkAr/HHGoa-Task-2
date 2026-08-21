"""Voice-enabled RAG for HH Goa 2026, Task 2.

Importing this package loads `.env` into the process environment.

**Why this exists.** Every provider in this codebase resolves its credential
through `os.getenv` at call time — `get_stt()` picks a provider from whichever
key is present, `OpenAICompatGenerator.available` gates the fallback chain the
same way. Nothing read `.env`, so a repo with a perfectly good
`ELEVENLABS_API_KEY=sk_...` on disk still started the server with `MockSTT` and
`MockGenerator` and reported `"stt": "mock"` on `/health`. The failure is silent
and it degrades to a *working* system, which is precisely what makes it
dangerous: it looks fine until someone checks which provider actually answered.
README and both PERSON docs tell you to create a `.env` to "enable the live
path", so the docs described behaviour the code did not have.

Rules, in the order they matter:

- **Real environment always wins.** A variable already set is never replaced, so
  `GROQ_API_KEY=x uvicorn ...`, CI secrets, and a container's `-e` flags all
  override the file. Deployment does not need a `.env` at all.
- **Empty assignments are skipped.** `.env.example` ships keys as bare
  `GROQ_API_KEY=`; setting that to `""` would be harmless for truthiness checks
  but would shadow a real value if the file is ever loaded with `override=True`.
- **Failure is never fatal.** A malformed line is skipped, not raised. Losing
  the server at startup over a stray character in an untracked file is a worse
  outcome than running with one missing key.

Set `VRAG_SKIP_DOTENV=1` to disable (the test suite does this, so results never
depend on an individual contributor's untracked `.env`).
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = ["load_dotenv", "find_dotenv"]

_QUOTES = ("'", '"')


def find_dotenv() -> Path | None:
    """Locate `.env`: working directory first, then the repo root.

    The repo-root fallback matters because the benchmarks are invoked as
    `python -m vrag.bench.<x>` from wherever the user happens to be standing.
    """
    for candidate in (Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"):
        if candidate.is_file():
            return candidate
    return None


def _parse_line(line: str) -> tuple[str, str] | None:
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None
    if line.startswith("export "):
        line = line[len("export "):].lstrip()

    key, _, value = line.partition("=")
    key = key.strip()
    if not key.replace("_", "").isalnum():
        return None  # not a shell-assignable name; ignore rather than guess

    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in _QUOTES:
        # Quoted values are taken verbatim: a '#' inside them is data, not a
        # comment. FLY_API_TOKEN in this repo is quoted for exactly that reason.
        return key, value[1:-1]

    # Unquoted: an inline comment must be whitespace-separated, so a bare '#'
    # inside a token (some API keys contain one) survives.
    hash_at = value.find(" #")
    if hash_at != -1:
        value = value[:hash_at].rstrip()
    return key, value


def load_dotenv(path: str | Path | None = None, *, override: bool = False) -> dict[str, str]:
    """Load `path` (default: `find_dotenv()`) into `os.environ`.

    Returns only the variables actually applied, so callers can log what changed
    without echoing secrets that were already set.
    """
    resolved = Path(path) if path is not None else find_dotenv()
    if resolved is None or not resolved.is_file():
        return {}

    try:
        text = resolved.read_text(encoding="utf-8")
    except OSError:
        return {}

    applied: dict[str, str] = {}
    for line in text.splitlines():
        parsed = _parse_line(line)
        if parsed is None:
            continue
        key, value = parsed
        if not value:
            continue  # bare `KEY=` is a placeholder, not an instruction to blank it
        if not override and os.environ.get(key):
            continue
        os.environ[key] = value
        applied[key] = value
    return applied


if os.getenv("VRAG_SKIP_DOTENV") != "1":  # pragma: no cover - import side effect
    load_dotenv()
