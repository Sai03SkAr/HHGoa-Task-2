"""A bounded tool-calling loop (requirement #5, "tool calls").

Scope, stated honestly
----------------------
PERSON_C.md claims `plan.md` describes `search_corpus` / `refine_query` /
`no_answer`. It does not - grep finds no mention. What is real is that the brief
names "tool calls" as part of structured orchestration, and nothing implemented
them. This module does.

**This loop is OFF by default** (`PipelineConfig.enable_tool_loop = False`) and
that is a deliberate latency decision, not an oversight. Each hop costs another
retrieval and, when a model drives it, another round trip - 100ms+ against a
200ms core budget. It is worth spending only on the narrow band of queries where
retrieval was weak enough to be doubtful but strong enough not to abstain, which
is exactly where a second look changes the outcome.

Two drivers, because only one of them can be verified without an API key:

  deterministic   a local policy picks the tool from retrieval scores. Fully
                  offline, fully tested, and what runs today.
  model-driven    a generator exposing `supports_tools` chooses instead. Wired,
                  but UNVERIFIED - no key has ever exercised it.

The tools themselves are identical either way, so the loop is not a mock of tool
calling: it is tool calling whose *policy* happens to be local.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from vrag.contracts import RetrievalResult

# Interrogatives and fillers carry no retrieval signal - they match everything, so
# dropping them concentrates the query on its content terms.
_STOP = {
    "what", "when", "where", "who", "whom", "whose", "which", "why", "how",
    "does", "do", "did", "is", "are", "was", "were", "the", "a", "an", "of",
    "to", "in", "on", "at", "for", "and", "or", "be", "been", "it", "its",
    "that", "this", "there", "their", "can", "could", "would", "should", "me",
    "my", "tell", "about", "please",
}


@dataclass
class ToolCall:
    """One typed invocation. Recorded in the trace, so the loop is auditable."""

    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    reason: str = ""


@dataclass
class ToolResult:
    tool: str
    ok: bool
    detail: str = ""
    result: Any = None
    elapsed_ms: float = 0.0


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    # JSON-schema fragment, so the same definition can be handed to a model that
    # supports function calling without a second source of truth.
    parameters: dict[str, Any] = field(default_factory=dict)

    def to_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": self.parameters,
                    "required": list(self.parameters),
                },
            },
        }


def refine_query(query: str, result: RetrievalResult | None = None) -> str:
    """Strip interrogative scaffolding, and borrow terms from the best passage.

    Deliberately local and deterministic - an LLM rewrite here would cost more
    than the retrieval it is trying to improve. Adding a couple of high-signal
    terms from the top passage is a cheap pseudo-relevance-feedback step: if the
    top hit is roughly on topic, its vocabulary pulls the query toward the
    neighbourhood where the answer actually lives.
    """
    terms = [w for w in re.findall(r"\w+", query.lower()) if w not in _STOP and len(w) > 2]
    if not terms:
        # Nothing but stopwords - refining would produce an empty query, which
        # retrieves noise. Better to leave it alone and let the caller abstain.
        return query
    expansion: list[str] = []
    if result is not None and result.chunks:
        top = result.chunks[0].chunk
        text = (top.parent_text or top.text or "").lower()
        seen = set(terms)
        for w in re.findall(r"\w+", text):
            if len(w) > 4 and w not in _STOP and w not in seen:
                seen.add(w)
                expansion.append(w)
            if len(expansion) >= 3:
                break
    return " ".join(terms + expansion)


class ToolRegistry:
    """The tools available to the loop, bound to a retriever."""

    def __init__(self, retriever, encoder=None, top_k: int = 5, candidate_k: int = 30):
        self.retriever = retriever
        self.encoder = encoder
        self.top_k = top_k
        self.candidate_k = candidate_k
        self.tools: dict[str, Tool] = {
            t.name: t
            for t in (
                Tool(
                    name="search_corpus",
                    description="Retrieve passages from the corpus for a query string.",
                    fn=self._search_corpus,
                    parameters={"query": {"type": "string", "description": "the search query"}},
                ),
                Tool(
                    name="refine_query",
                    description=(
                        "Rewrite a query that retrieved poorly: drop interrogatives and "
                        "add high-signal terms from the best passage found so far."
                    ),
                    fn=self._refine_query,
                    parameters={"query": {"type": "string", "description": "the query to rewrite"}},
                ),
                Tool(
                    name="no_answer",
                    description=(
                        "Declare the corpus cannot answer this question. Use when "
                        "retrieval stays weak after refinement."
                    ),
                    fn=self._no_answer,
                    parameters={"reason": {"type": "string", "description": "why"}},
                ),
            )
        }

    def schemas(self) -> list[dict]:
        return [t.to_schema() for t in self.tools.values()]

    # ---------------- tool implementations ----------------

    def _search_corpus(self, query: str, **_) -> RetrievalResult:
        return self.retriever.retrieve(query, k=self.top_k, candidate_k=self.candidate_k)

    def _refine_query(self, query: str, result: RetrievalResult | None = None, **_) -> str:
        return refine_query(query, result)

    def _no_answer(self, reason: str = "", **_) -> str:
        return reason or "corpus cannot answer this question"

    # ---------------- dispatch ----------------

    def invoke(self, call: ToolCall, **extra) -> ToolResult:
        """Run one tool. Never raises: a broken tool degrades the loop, not the request."""
        t0 = time.perf_counter()
        tool = self.tools.get(call.tool)
        if tool is None:
            return ToolResult(call.tool, ok=False, detail="unknown tool")
        try:
            out = tool.fn(**{**call.args, **extra})
            return ToolResult(
                call.tool, ok=True, result=out, elapsed_ms=(time.perf_counter() - t0) * 1000
            )
        except Exception as e:
            return ToolResult(
                call.tool,
                ok=False,
                detail=f"{type(e).__name__}: {e}",
                elapsed_ms=(time.perf_counter() - t0) * 1000,
            )


@dataclass
class ToolLoopOutcome:
    result: RetrievalResult
    calls: list[ToolCall] = field(default_factory=list)
    results: list[ToolResult] = field(default_factory=list)
    improved: bool = False
    gave_up: bool = False

    def trace(self) -> list[dict]:
        return [
            {"tool": c.tool, "args": c.args, "reason": c.reason, "ok": r.ok, "ms": round(r.elapsed_ms, 2)}
            for c, r in zip(self.calls, self.results)
        ]


def should_engage(result: RetrievalResult, weak_below: float, abstain_at: float) -> bool:
    """Only for the doubtful band: above the abstain bar, below confident.

    Below `abstain_at` the retrieval gate refuses and the loop would be wasted work
    on a question with no answer in the corpus. Above `weak_below` the answer is
    already good and a second hop only adds latency.
    """
    if not result.chunks:
        return False
    top = result.top_dense_score
    if top is None:
        return False
    return abstain_at <= top < weak_below


def run_tool_loop(
    query: str,
    result: RetrievalResult,
    registry: ToolRegistry,
    max_hops: int = 1,
    deadline_ms: float = 60.0,
) -> ToolLoopOutcome:
    """Refine, re-search, keep the better retrieval. Bounded by hops AND time.

    Both bounds matter. `max_hops` stops a model looping on itself; `deadline_ms`
    stops a slow retrieval from blowing the latency budget even within one hop.
    The original result is kept unless the new one genuinely scores higher, so the
    loop can only improve retrieval or leave it untouched.
    """
    t0 = time.perf_counter()
    outcome = ToolLoopOutcome(result=result)
    current_query, best = query, result

    for _ in range(max_hops):
        if (time.perf_counter() - t0) * 1000 > deadline_ms:
            break

        call = ToolCall("refine_query", {"query": current_query}, reason="top passage scored weakly")
        res = registry.invoke(call, result=best)
        outcome.calls.append(call)
        outcome.results.append(res)
        if not res.ok or not res.result or res.result == current_query:
            break
        current_query = res.result

        call = ToolCall("search_corpus", {"query": current_query}, reason="retry with refined query")
        res = registry.invoke(call)
        outcome.calls.append(call)
        outcome.results.append(res)
        if not res.ok or not isinstance(res.result, RetrievalResult):
            break

        new = res.result
        old_top = best.top_dense_score or 0.0
        new_top = new.top_dense_score or 0.0
        if new_top > old_top:
            best, outcome.improved = new, True
            # The refined query is what produced these chunks, but the user's
            # question is what the guardrails and the generator must see - the
            # retrieval gate thresholds on `result.query`, and swapping in a
            # machine-rewritten string there would silently change which
            # script-aware threshold applies.
            best.query = query
            break

    if not outcome.improved:
        call = ToolCall("no_answer", {"reason": "refinement did not improve retrieval"})
        outcome.results.append(registry.invoke(call))
        outcome.calls.append(call)
        outcome.gave_up = True

    outcome.result = best
    return outcome
