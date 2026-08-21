"""Durable request traces.

Traces are not debug logging - they ARE the latency analytics (requirement #4).
`/latency` computes P50/P70/P100 from them, which means that while they lived only
in `RAGHarness.traces`, every deploy and every restart silently reset the numbers
the submission depends on. A demo restarted five minutes before being shown would
report percentiles over a handful of requests.

Two problems, both fixed here:

  persistence   append one JSON object per line, so history survives restarts
  unbounded     the in-memory list grew forever; a long-running server leaks

JSONL rather than a database: it is append-only, survives a hard kill mid-write
with at most one truncated final line, and is directly greppable. There is no
query pattern here that wants more.
"""

from __future__ import annotations

import json
import threading
from collections import deque
from pathlib import Path

DEFAULT_TRACE_PATH = "data/traces/traces.jsonl"

# Size cap. Traces are ~400 bytes, so 200k lines is roughly 80MB. Past the cap the
# file is truncated to the newest RETAIN_LINES rather than rotated: latency
# percentiles care about recent behaviour, and nothing reads month-old traces.
MAX_LINES = 200_000
RETAIN_LINES = 50_000


class JSONLTraceSink:
    """Append-only trace writer, usable directly as `RAGHarness(trace_sink=...)`.

    Writing must never take down a request. The pipeline's contract is that no
    path can raise, and an unwritable disk is not a reason to fail an answer the
    user is waiting for - so write errors are swallowed and counted.
    """

    def __init__(self, path: str | Path = DEFAULT_TRACE_PATH, max_lines: int = MAX_LINES):
        self.path = Path(path)
        self.max_lines = max_lines
        self.write_errors = 0
        self._lock = threading.Lock()
        self._since_check = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            try:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
                self._since_check += 1
                # Counting lines on every write would make this O(file). Check
                # periodically instead; overshooting the cap slightly is harmless.
                if self._since_check >= 1000:
                    self._since_check = 0
                    self._truncate_if_needed()
            except OSError:
                self.write_errors += 1

    def _truncate_if_needed(self) -> None:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                lines = f.readlines()
            if len(lines) <= self.max_lines:
                return
            keep = lines[-RETAIN_LINES:]
            tmp = self.path.with_suffix(".jsonl.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                f.writelines(keep)
            tmp.replace(self.path)
        except OSError:
            self.write_errors += 1


def load_traces(path: str | Path = DEFAULT_TRACE_PATH, limit: int | None = None) -> list[dict]:
    """Read traces back, newest last.

    A truncated or corrupt final line is skipped rather than raising - the file is
    append-only and a hard kill mid-write is an expected way for it to end.
    """
    p = Path(path)
    if not p.exists():
        return []
    out: deque[dict] = deque(maxlen=limit) if limit else deque()
    try:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        return []
    return list(out)
