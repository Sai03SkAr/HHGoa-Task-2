# Memory — what the service actually costs to host

**Why this was measured.** A5 (deployment) was blocked, and the recorded next
step in `PERSON_A_HANDOFF.md` was to "try Koyeb with `MAX_DOCS` cut hard enough
to fit 512MB", noting the outcome was *"genuinely unknown, not
confirmed-impossible"*. This is that measurement. It did not confirm the plan —
it killed it, and found a real memory defect on the way.

**Method.** `scripts/measure_memory.py` runs each corpus size in a **fresh
subprocess** — measuring them in one process charges every size for the peak of
the largest one before it, since neither the allocator nor the ONNX runtime
returns freed pages promptly. Each child builds the shipped index
(`CrossLingualChunking(PassageNativeChunking(), aligned_langs=["hi","ta"])`),
serves one English, one Hindi and one Tamil query — the encoder allocates its
inference arenas lazily, so a built-but-never-queried index understates
steady-state — then reports `ru_maxrss`.

**Caveat, stated up front:** these are **macOS** numbers (Apple Silicon). Linux
container RSS will differ, and the Dockerfile has never been built (there is no
Docker on this machine). The ~3× gap against a 512 MB cap is far too large to be
explained by platform variance, but treat the absolute figures as indicative
rather than as a Linux measurement.

```bash
PYTHONPATH=src python scripts/measure_memory.py 250 500 1000 2000 4000
```

---

## 1. The floor is the encoder, not the corpus

Measured by loading one component at a time in a single process:

| after loading | peak RSS | delta |
|---|---|---|
| bare Python 3.12 | 13.6 MB | — |
| + numpy | 24.8 MB | +11.2 |
| + hnswlib | 25.3 MB | +0.5 |
| + all `vrag` imports | 28.9 MB | +3.6 |
| **+ ONNX encoder loaded (`warmup()`)** | **824.5 MB** | **+795.6** |
| + 5 encodes (inference arenas) | 824.5 MB | +0.0 |

**The ONNX embedding model costs 795 MB on load, before a single document is
indexed.** That alone is 1.55× Koyeb's entire 512 MB free instance. hnswlib —
the thing `fly.toml` cited when it asked for 2 GB — costs **0.5 MB** to import,
and the index built on top of it is a rounding error next to the encoder.

This inverts the assumption the deployment plan was built on. `fly.toml`'s
comment read *"hnswlib holds 8,000 chunks × 384 dims in RAM alongside the ONNX
runtime"*, which put the index first and the runtime second. It is the other way
round, and by more than three orders of magnitude at import time.

---

## 2. The bug this exposed: peak RSS was flat in corpus size

`load_corpus` read the entire `docs.jsonl` — 175 MB, 59,351 documents — via
`read_text().splitlines()`, built a `Document` for every one, and returned the
lot. The server then did `docs[:max_docs]` and discarded the rest. That form
holds three simultaneous copies of the file (decoded string, list of lines,
parsed objects) and pays for all of them **whether the caller wants 250
documents or 4,000**.

The signature of the bug is that memory did not respond to the knob meant to
control it:

| MAX_DOCS | chunks | peak RSS **before** | peak RSS **after** | saved |
|---:|---:|---:|---:|---:|
| 250 | 750 | 1496.5 MB | **1081.1 MB** | −415 MB |
| 500 | 1,500 | 1439.8 MB | **1132.5 MB** | −307 MB |
| 1,000 | 3,000 | 1580.6 MB | **1193.3 MB** | −387 MB |
| 2,000 | 6,000 | 1585.9 MB | **1034.7 MB** | −551 MB |
| 4,000 | 12,000 | *not measured* | **1098.9 MB** | — |

Before the fix, going from 250 to 2,000 documents — an 8× larger index — moved
peak RSS by 6%. The corpus was never what dominated; the *discarded* corpus was.

**The fix** (`load_corpus(..., max_docs=N, load_queries=False)`) streams the file
line by line and stops at N. Truncation is a **prefix**, exactly matching the
`docs[:max_docs]` every caller already applied, so the indexed document set — and
therefore every published retrieval number — is unchanged. `load_queries=False`
skips `queries.jsonl` entirely; the server never uses the eval queries, only the
benchmarks do. Regression tests: `tests/test_ingest.py`.

Remaining variance after the fix (1035–1193 MB) is allocator noise, not a trend:
4,000 documents costs *less* than 1,000 in these runs. Consistent with §1 — what
is left is the encoder, and it is constant.

---

## 3. What this means for deployment

**Koyeb's 512 MB free instance is not viable, and no `MAX_DOCS` value changes
that.** The recorded plan was to shrink the corpus until it fit. The corpus is
not the cost. The encoder is, it is fixed, and it is 1.55× the whole budget on
its own. (Independently: Koyeb's pricing page no longer lists a free compute
tier at all — it now starts at Pro $29/mo. Either fact alone closes this path.)

**The 2 GB floor in `fly.toml` is correct but for the wrong reason** — and it now
has real headroom. The full benchmarked configuration (4,000 docs / 12,000
chunks) peaks at **1,099 MB**, so a 2 GB instance runs at ~55% with the fix, and
a 1 GB instance is borderline rather than hopeless. Before the fix, 2,000 docs
alone hit 1,586 MB and 2 GB was genuinely tight.

**If a small instance is ever needed, the lever is the encoder, not the corpus.**
Untested, in rough order of expected value:

1. **ONNX Runtime arena configuration.** 795 MB is implausible for a quantized
   33M-parameter MiniLM — the weights are a small fraction of that. This looks
   like the arena allocator reserving aggressively.
   `arena_extend_strategy=kSameAsRequested`, capped arenas, or
   `intra_op_num_threads=1` are the usual levers, and none has been tried.
2. **A smaller encoder** — but any replacement must be re-verified against the
   cross-lingual numbers in `EMBEDDING.md` (Hindi↔English relevant 0.653 vs
   unrelated 0.103) *and* the Tamil result in `MULTILINGUAL.md`, which is already
   the weakest link.
3. **A hosted embedding API** — rejected in `CONTEXT.md` §3 for costing 80–150 ms
   against a 200 ms budget. Trading the latency claim for hosting cost is a
   different project.

None of these is on the critical path for the submission: the chosen deployment
is a Cloudflare tunnel from a laptop, where 1.1 GB is irrelevant.

---

## 4. Startup time (the other reason this must not be serverless)

Index build, measured in the same runs:

| MAX_DOCS | build time |
|---:|---:|
| 250 | 11.8 s |
| 500 | 23.4 s |
| 1,000 | 40.2 s |
| 2,000 | 76.9 s |
| 4,000 | **154.3 s** |

Linear in corpus size, ~26 docs/sec end to end. This is the documented reason for
the persistent-VM constraint (`docs/LATENCY.md`): on a scale-to-zero platform
every cold start pays 154 s and P100 stops being a millisecond number. It is also
why the Docker `HEALTHCHECK` uses `start-period=240s` — 154 s measured here sits
inside that, with margin.
