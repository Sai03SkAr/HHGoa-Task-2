# File Ownership — how three people work without blocking each other

Each person owns a **disjoint set of files**. If you only touch files you own, you can
work and push independently and git will never conflict.

| Path | Owner |
|---|---|
| `src/vrag/stt/**` | **A** |
| `web/**` | **A** |
| `Dockerfile`, `fly.toml` / deploy config | **A** |
| `src/vrag/bench/stt_eval.py` *(new)* | **A** |
| `tests/test_stt.py` *(new)* | **A** |
| `src/vrag/chunking/**` | **B** |
| `src/vrag/index/**` | **B** |
| `src/vrag/embed/**` | **B** |
| `src/vrag/guardrails/**` | **B** |
| `src/vrag/bench/retrieval_eval.py` | **B** |
| `src/vrag/bench/guardrail_eval.py` | **B** |
| `data/redteam/**` | **B** |
| `tests/test_chunking.py`, `test_index.py`, `test_guardrails.py` | **B** |
| `src/vrag/llm/**` | **C** |
| `src/vrag/harness/**` | **C** |
| `src/vrag/api/server.py` | **C** |
| `src/vrag/bench/latency.py` | **C** |
| `src/vrag/bench/answer_eval.py` *(new)* | **C** |
| `tests/test_orchestrator.py`, `test_api.py`, `test_llm.py` | **C** |

## Frozen — do not edit without telling the other two

`src/vrag/contracts.py` is the shared interface every stage passes through. Changing a
field breaks the other two people's code silently. If you genuinely need a new field,
**add** it with a default (never rename or remove), and say so in the team chat.

## API keys — each person gets their own

All free tier, all self-signup. **Nobody waits on anybody.**

| Person | Key | Where |
|---|---|---|
| A | `ELEVENLABS_API_KEY`, `SARVAM_API_KEY` | elevenlabs.io · sarvam.ai |
| B | *(none — all work is offline)* | — |
| C | `GROQ_API_KEY` | console.groq.com |

Put yours in `.env` (already gitignored). **Never commit a key.**

## Before every push

```bash
.venv/bin/python -m pytest tests/ -p no:warnings    # must be green
git pull --rebase && git push
```
