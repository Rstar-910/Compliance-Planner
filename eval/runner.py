"""Run the planner over the eval set and score it. Used by `evaluate` and by `optimize`."""
from __future__ import annotations

import asyncio
import csv
import json
import logging
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.config import StepSelection
from app.llm.budget import RequestBudget
from app.llm.types import AllModelsFailed, BudgetExceeded, ChatRequest
from app.pipeline.planner import PipelineError, parse_json
from app.runtime import Runtime
from eval import scoring

log = logging.getLogger("eval")


class QuotaExhausted(Exception):
    """A model ran out of its provider's DAILY quota mid-evaluation. Stop and resume later:
    everything answered so far is in the response cache."""


def load_scenarios(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path) if l.strip()]


@dataclass
class ScenarioResult:
    id: str
    ok: bool
    error: str = ""
    judged: bool = True
    accuracy: float = 0.0
    citation_recall: float = 0.0
    hallucination_rate: float = 1.0
    quality: float = 0.0
    claims: int = 0
    bad_claims: int = 0
    stale_claims: int = 0
    raw_claims: int = 0
    raw_ungrounded: int = 0
    cost_usd: float = 0.0          # nominal cost (what the call would cost without the cache)
    judge_cost_usd: float = 0.0
    latency_ms: float = 0.0
    models: str = ""
    calls: list = field(default_factory=list)   # per LLM call: step, model, in, out, cached
    answer: dict = field(default_factory=dict)
    judge: dict = field(default_factory=dict)   # raw judge verdict (for diagnosis)
    trace: dict = field(default_factory=dict)   # retrieval + raw draft (for diagnosis)


@dataclass
class EvalSummary:
    n: int
    ok: int
    unjudged: int
    accuracy: float
    citation_recall: float
    hallucination_rate: float
    raw_hallucination_rate: float
    quality: float
    cost_per_answer: float
    p50_latency_ms: float
    p95_latency_ms: float
    judge_cost_usd: float
    results: list[ScenarioResult]

    def row(self) -> dict:
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in self.__dict__.items() if k != "results"}


def _pct(xs, q):
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = max(0, min(len(xs) - 1, int(round(q * (len(xs) - 1)))))
    return xs[k]


async def judge(rt: Runtime, judge_chain: list[str], scenario: dict, items: list[dict]) -> tuple[dict | None, float]:
    budget = RequestBudget(cap_usd=None)
    req = ChatRequest(messages=[{"role": "system", "content": scoring.JUDGE_SYSTEM},
                                {"role": "user", "content": scoring.judge_user(scenario, items)}],
                      max_tokens=1200, json_mode=True)
    try:
        res = await rt.router.chat("judge", judge_chain, req, budget)
        return parse_json(res.text), sum(c.cost_usd for c in budget.calls)
    except (ValueError, AllModelsFailed) as e:
        log.warning("judge failed for %s: %s", scenario["id"], e)
        return None, sum(c.cost_usd for c in budget.calls)


async def run_one(rt: Runtime, scenario: dict, selection: dict[str, StepSelection] | None,
                  judge_chain: list[str], per_answer_cap: float | None) -> ScenarioResult:
    budget = RequestBudget(cap_usd=per_answer_cap)
    t0 = time.perf_counter()
    try:
        answer = await rt.planner.plan(scenario["scenario"], budget, selection=selection, trace=True)
    except BudgetExceeded as e:
        if e.scope == "total":
            raise   # the run's money is gone: stop the whole evaluation
        return ScenarioResult(scenario["id"], False, f"budget: {e}", cost_usd=sum(c.cost_usd for c in budget.calls))
    except AllModelsFailed as e:
        if e.kind == "quota_exhausted":
            raise QuotaExhausted(str(e)[:300]) from e
        return ScenarioResult(scenario["id"], False, f"{type(e).__name__}: {str(e)[:200]}",
                              cost_usd=sum(c.cost_usd for c in budget.calls),
                              latency_ms=(time.perf_counter() - t0) * 1000)
    except PipelineError as e:
        return ScenarioResult(scenario["id"], False, f"{type(e).__name__}: {str(e)[:200]}",
                              cost_usd=sum(c.cost_usd for c in budget.calls),
                              latency_ms=(time.perf_counter() - t0) * 1000)
    trace = answer.pop("_trace", {})
    det = scoring.deterministic_checks(scenario, answer, rt.index.pages)
    verdict, judge_cost = await judge(rt, judge_chain, scenario, det["items"])
    scores = scoring.combine(scenario, det, verdict)
    raw_total, raw_bad = scoring.raw_draft_grounding(trace, rt.index.pages)
    return ScenarioResult(
        scenario["id"], True, judged=scores["judged"], accuracy=scores["accuracy"], citation_recall=scores["citation_recall"],
        hallucination_rate=scores["hallucination_rate"], quality=scores["quality"], claims=scores["claims"],
        bad_claims=scores["bad_claims"], stale_claims=scores["stale_claims"], raw_claims=raw_total,
        raw_ungrounded=raw_bad, cost_usd=trace.get("nominal_cost_usd", answer["usage"]["cost_usd"]),
        judge_cost_usd=judge_cost, latency_ms=trace.get("nominal_latency_ms", answer["usage"]["latency_ms"]),
        models=",".join(f"{m['step']}={m['model']}" for m in answer["usage"]["models"]),
        calls=trace.get("calls", []), answer=answer, judge=verdict or {}, trace=trace)


async def evaluate(rt: Runtime, scenarios: list[dict], judge_chain: list[str],
                   selection: dict[str, StepSelection] | None = None, concurrency: int = 4,
                   per_answer_cap: float | None = None) -> EvalSummary:
    sem = asyncio.Semaphore(concurrency)
    stop: list[BaseException] = []

    async def guarded(s):
        async with sem:
            if stop:
                return None   # a daily quota or the money ran out: don't start new scenarios
            try:
                return await run_one(rt, s, selection, judge_chain, per_answer_cap)
            except (QuotaExhausted, BudgetExceeded) as e:
                stop.append(e)
                return None

    results = await asyncio.gather(*[guarded(s) for s in scenarios])
    if stop:
        raise stop[0]
    return summarize(list(results))


def summarize(results: list[ScenarioResult]) -> EvalSummary:
    ok = [r for r in results if r.ok]
    # Failed answers count as quality 0 so a cheap-but-flaky model can't look good. Answers the
    # judge could not grade (judge provider down) are left out of the judged means instead of
    # counting as 0: that is a measurement failure, not an answer failure.
    graded = [r for r in results if not r.ok or r.judged]
    ng = len(graded)
    n = len(results)
    mean = lambda xs: statistics.fmean(xs) if xs else 0.0
    claims = sum(r.claims for r in ok)
    raw_claims = sum(r.raw_claims for r in ok)
    return EvalSummary(
        n=n, ok=len(ok), unjudged=n - ng,
        accuracy=sum(r.accuracy for r in graded if r.ok) / ng if ng else 0.0,
        citation_recall=sum(r.citation_recall for r in ok) / n if n else 0.0,
        hallucination_rate=(sum(r.bad_claims for r in ok) / claims) if claims else 0.0,
        raw_hallucination_rate=(sum(r.raw_ungrounded for r in ok) / raw_claims) if raw_claims else 0.0,
        quality=sum(r.quality for r in graded if r.ok) / ng if ng else 0.0,
        cost_per_answer=mean([r.cost_usd for r in results]),
        p50_latency_ms=_pct([r.latency_ms for r in ok], 0.5),
        p95_latency_ms=_pct([r.latency_ms for r in ok], 0.95),
        judge_cost_usd=sum(r.judge_cost_usd for r in results),
        results=results,
    )


def write_results_csv(path: Path, summary: EvalSummary) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["id", "ok", "error", "judged", "quality", "accuracy", "citation_recall", "hallucination_rate", "claims",
            "bad_claims", "stale_claims", "raw_claims", "raw_ungrounded", "cost_usd", "judge_cost_usd",
            "latency_ms", "models"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in summary.results:
            w.writerow({c: getattr(r, c) for c in cols})
