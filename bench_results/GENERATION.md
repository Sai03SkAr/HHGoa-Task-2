# Generation Leg — citations, language, latency

Model: `groq:openai/gpt-oss-20b` · n=36 live streams, 0 errors.
Reproduce: `GROQ_API_KEY=... python -m vrag.bench.generation_eval --n 36`

Corpus-free by design: every number here is a property of the generation
leg alone, so it can be re-measured in two minutes without building an index.

## Correctness

| metric | value |
|---|---|
| citation validity | 1.000 (28 citations) |
| answers with no citation | 0 |
| language fidelity | 1.000 |
| abstains when unanswerable | 1.000 |
| abstains when answerable (false refusal) | 0.000 |

## Latency

| metric | p50 | p70 | p90 | p95 | p100 | mean |
|---|---|---|---|---|---|---|
| total | 495 ms | 512 ms | 646 ms | 692 ms | 702 ms | 488 ms |
| TTFT | 442 ms | 461 ms | 569 ms | 623 ms | 666 ms | 448 ms |

Per-language total:

| language | p50 | p90 | p100 | n |
|---|---|---|---|---|
| en | 483 ms | 540 ms | 553 ms | 12 |
| hi | 463 ms | 646 ms | 702 ms | 12 |
| ta | 500 ms | 660 ms | 692 ms | 12 |

`StageBudgets.generate_ms` is set from the p90 of the total row — see the
comment in `harness/orchestrator.py` for why a retry deadline is chosen
from a failure time rather than from TTFT.
