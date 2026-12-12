"""Run the planner over the eval set and score it. Used by `evaluate` and by `optimize`."""
from __future__ import annotations

import asyncio
import csv
import json
import logging
import statistics
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from app.config import StepSelection
from app.llm.budget import RequestBudget
from app.llm.types import AllModelsFailed, BudgetExceeded, ChatRequest
from app.pipeline.planner import PipelineError, parse_json
from app.pipeline.prompts import JSON_REPAIR
from app.runtime import Runtime
from eval import scoring
from eval.stats import bootstrap_ci

log = logging.getLogger("eval")


class QuotaExhausted(Exception):
    """A model ran out of its provider's DAILY quota mid-evaluation. Stop and resume later:
    everything answered so far is in the response cache."""


SPLITS = ("dev", "held_out", "all")


def load_scenarios(path: Path, split: str = "all") -> list[dict]:
    """split: dev (used while tuning; optimize uses only these), held_out (never used while tuning:
    shows whether results carry over to unseen scenarios), or all."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    rows = [json.loads(line) for line in open(path) if line.strip()]
    return rows if split == "all" else [r for r in rows if r.get("split", "dev") == split]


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
    violations: int = 0            # must_not_include statements the answer asserted
    hedged_points: int = 0         # plan / not_allowed key points covered only as an open question
    plan_na_points: int = 0
    sections: dict = field(default_factory=dict)   # section -> [key points, score sum]
    raw_claims: int = 0
    raw_ungrounded: int = 0
    cost_usd: float = 0.0          # nominal cost (what the call would cost without the cache)
    judge_cost_usd: float = 0.0
    latency_ms: float = 0.0
    models: str = ""
    judge_model: str = ""          # the model that graded this answer (empty if unjudged)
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
    judges: dict                   # judge model -> number of answers it graded
    violations: int = 0            # must_not_include statements asserted, over all answers
    violation_rate: float = 0.0    # share of graded answers that asserted at least one
    hedging_rate: float = 0.0      # share of plan / not_allowed key points covered only as open questions
    section_accuracy: dict = field(default_factory=dict)   # plan / not_allowed / open_question -> mean score
    ci95: dict = field(default_factory=dict)   # metric -> [low, high]: 95% bootstrap interval over scenarios
    results: list[ScenarioResult] = field(default_factory=list)

    def row(self) -> dict:
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in self.__dict__.items() if k != "results"}


def _pct(xs, q):
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = max(0, min(len(xs) - 1, int(round(q * (len(xs) - 1)))))
    return xs[k]


@dataclass
class JudgePanel:
    """Who grades an answer.

    Consistency rules: (1) one fixed judge model, never a silent fallback to a different model;
    a judge that keeps failing leaves the scenario "unjudged" (excluded from the means and counted),
    so every reported score comes from the same grader. (2) No model grades its own family's work
    (LLM judges favour their own family's writing): if the answer was drafted by the primary judge's
    family, the alternate judge grades it instead. eval.judge_agreement measures how closely the
    two judges agree.
    """
    primary: str
    alternate: str | None = None
    families: dict[str, str] = field(default_factory=dict)   # model id -> family
    attempts: int = 3                                        # tries on the same judge
    note: str = ""          # why the judge differs from config/pipeline.yaml (set by the CLI), else empty

    def pick(self, draft_model: str | None) -> str:
        fam = self.families.get(draft_model or "")
        if fam and self.alternate and fam == self.families.get(self.primary):
            if self.families.get(self.alternate) == fam:
                log.warning("judge %s and alternate %s are both from the draft model's family %s",
                            self.primary, self.alternate, fam)
            return self.alternate
        return self.primary

    @property
    def models(self) -> list[str]:
        return [m for m in (self.primary, self.alternate) if m]


async def judge(rt: Runtime, judge_model: str, scenario: dict, items: list[dict],
                attempts: int = 3) -> tuple[dict | None, float]:
    """Grade one answer with exactly `judge_model`. Returns (verdict or None, cost)."""
    budget = RequestBudget(cap_usd=None)
    req = ChatRequest(messages=[{"role": "system", "content": scoring.JUDGE_SYSTEM},
                                {"role": "user", "content": scoring.judge_user(scenario, items)}],
                      max_tokens=4000, json_mode=True)
    def cost():
        return sum(c.cost_usd for c in budget.calls)
    for attempt in range(attempts):
        try:
            res = await rt.router.chat("judge", [judge_model], req, budget)
        except AllModelsFailed as e:
            log.warning("judge %s failed for %s (attempt %d/%d): %s", judge_model, scenario["id"],
                        attempt + 1, attempts, str(e)[:200])
            if e.kind == "quota_exhausted" or attempt == attempts - 1:
                return None, cost()
            await asyncio.sleep(35 * (attempt + 1))   # longer than the breaker cooldown (30 s)
            continue
        try:
            return parse_json(res.text), cost()
        except ValueError:
            log.warning("judge %s returned invalid JSON for %s; asking again", judge_model, scenario["id"])
            # A changed request (not a cache hit): show the bad reply and ask for JSON only.
            req = ChatRequest(messages=req.messages[:2] + [{"role": "assistant", "content": res.text[:6000]},
                                                           {"role": "user", "content": JSON_REPAIR}],
                              max_tokens=4000, json_mode=True)
    return None, cost()


async def run_one(rt: Runtime, scenario: dict, selection: dict[str, StepSelection] | None,
                  panel: JudgePanel, per_answer_cap: float | None, frozen: dict | None = None) -> ScenarioResult:
    budget = RequestBudget(cap_usd=per_answer_cap)
    t0 = time.perf_counter()
    try:
        answer = await rt.planner.plan(scenario["scenario"], budget, selection=selection, trace=True, frozen=frozen)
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
    draft_model = next((m["model"] for m in answer["usage"]["models"] if m["step"] == "draft"), None)
    judge_model = panel.pick(draft_model)
    verdict, judge_cost = await judge(rt, judge_model, scenario, det["items"], attempts=panel.attempts)
    scores = scoring.combine(scenario, det, verdict)
    raw_total, raw_bad = scoring.raw_draft_grounding(trace, rt.index.pages)
    return ScenarioResult(
        scenario["id"], True, judged=scores["judged"], accuracy=scores["accuracy"],
        citation_recall=scores["citation_recall"],
        hallucination_rate=scores["hallucination_rate"], quality=scores["quality"], claims=scores["claims"],
        bad_claims=scores["bad_claims"], stale_claims=scores["stale_claims"], violations=scores["violations"],
        hedged_points=scores["hedged_points"], plan_na_points=scores["plan_na_points"], sections=scores["sections"],
        raw_claims=raw_total,
        raw_ungrounded=raw_bad, cost_usd=trace.get("nominal_cost_usd", answer["usage"]["cost_usd"]),
        judge_cost_usd=judge_cost, latency_ms=trace.get("nominal_latency_ms", answer["usage"]["latency_ms"]),
        models=",".join(f"{m['step']}={m['model']}" for m in answer["usage"]["models"]),
        calls=trace.get("calls", []), answer=answer, judge=verdict or {}, trace=trace,
        judge_model=judge_model if verdict is not None else "")


async def evaluate(rt: Runtime, scenarios: list[dict], panel: JudgePanel,
                   selection: dict[str, StepSelection] | None = None, concurrency: int = 4,
                   per_answer_cap: float | None = None, frozen: dict[str, dict] | None = None) -> EvalSummary:
    """frozen: scenario id -> saved inputs ({"analysis", "chunk_ids"}) to replay draft + verify only."""
    sem = asyncio.Semaphore(concurrency)
    stop: list[BaseException] = []

    async def guarded(s):
        async with sem:
            if stop:
                return None   # a daily quota or the money ran out: don't start new scenarios
            try:
                return await run_one(rt, s, selection, panel, per_answer_cap,
                                     frozen=(frozen or {}).get(s["id"]) if frozen is not None else None)
            except (QuotaExhausted, BudgetExceeded) as e:
                stop.append(e)
                return None

    results = await asyncio.gather(*[guarded(s) for s in scenarios])
    if stop:
        raise stop[0]
    return summarize(list(results))


def _section_accuracy(results: list[ScenarioResult]) -> dict:
    tot: dict[str, list[float]] = {}
    for r in results:
        for sec, (n, score) in r.sections.items():
            t = tot.setdefault(sec, [0, 0.0])
            t[0] += n
            t[1] += score
    return {sec: round(score / n, 4) for sec, (n, score) in tot.items() if n}


def summarize(results: list[ScenarioResult]) -> EvalSummary:
    ok = [r for r in results if r.ok]
    # Failed answers count as quality 0 so a cheap-but-flaky model can't look good. Answers the
    # judge could not grade (judge provider down) are left out of the judged means instead of
    # counting as 0: that is a measurement failure, not an answer failure.
    graded = [r for r in results if not r.ok or r.judged]
    ng = len(graded)
    n = len(results)
    def mean(xs):
        return statistics.fmean(xs) if xs else 0.0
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
        judges=dict(Counter(r.judge_model for r in ok if r.judge_model)),
        violations=sum(r.violations for r in ok),
        violation_rate=(sum(1 for r in graded if r.ok and r.violations) / ng) if ng else 0.0,
        hedging_rate=(sum(r.hedged_points for r in ok if r.judged) / plan_na) if (plan_na := sum(
            r.plan_na_points for r in ok if r.judged)) else 0.0,
        section_accuracy=_section_accuracy([r for r in ok if r.judged]),
        ci95=_intervals(results, graded, ok),
        results=results,
    )


def _intervals(results, graded, ok) -> dict:
    """95% intervals for the headline metrics, each over the same scenarios and in the same form (mean or pooled
    ratio) as the figure itself. With ~30 scenarios they are wide: report them next to the means."""
    def ci(items, stat):
        _, lo, hi = bootstrap_ci(items, stat, n_boot=2000)
        return [round(lo, 4), round(hi, 4)]

    def halluc(rs):
        claims = sum(r.claims for r in rs)
        return sum(r.bad_claims for r in rs) / claims if claims else 0.0

    return {"quality": ci([r.quality if r.ok else 0.0 for r in graded], statistics.fmean),
            "accuracy": ci([r.accuracy if r.ok else 0.0 for r in graded], statistics.fmean),
            "citation_recall": ci([r.citation_recall if r.ok else 0.0 for r in results], statistics.fmean),
            "hallucination_rate": ci(ok, halluc)}


def write_results_csv(path: Path, summary: EvalSummary) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["id", "ok", "error", "judged", "quality", "accuracy", "citation_recall", "hallucination_rate", "claims",
            "bad_claims", "stale_claims", "violations", "hedged_points", "plan_na_points", "raw_claims",
            "raw_ungrounded", "cost_usd", "judge_cost_usd", "latency_ms", "models", "judge_model"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in summary.results:
            w.writerow({c: getattr(r, c) for c in cols})


SPLIT_KEYS = ("n", "ok", "unjudged", "quality", "accuracy", "citation_recall", "hallucination_rate", "hedging_rate",
              "violations", "cost_per_answer", "ci95")


def write_run(out: Path, summary: EvalSummary, scenarios: list[dict], extra: dict) -> dict:
    """Write a run: <out>.csv (per scenario), <out>.answers.jsonl (full answers, verdicts and traces) and
    <out>.summary.json (overall, per split and per category, plus `extra`: models, judge, spend, run details).
    Returns the summary row."""
    write_results_csv(out, summary)
    with open(out.with_suffix(".answers.jsonl"), "w") as f:
        for r in summary.results:
            f.write(json.dumps({"id": r.id, "ok": r.ok, "error": r.error, "answer": r.answer,
                                "judge": r.judge, "trace": r.trace}) + "\n")
    row = {**summary.row(), **extra}
    split_of = {sc["id"]: sc.get("split", "dev") for sc in scenarios}
    row["by_split"] = {}
    for sp in sorted(set(split_of.values())):
        part = summarize([r for r in summary.results if split_of.get(r.id) == sp]).row()
        row["by_split"][sp] = {k: part[k] for k in SPLIT_KEYS}
    cats = {sc["id"]: sc.get("category", []) for sc in scenarios}
    row["by_category"] = {}
    for cat in sorted({c for cs in cats.values() for c in cs}):
        part = summarize([r for r in summary.results if cat in cats.get(r.id, [])]).row()
        row["by_category"][cat] = {k: part[k] for k in SPLIT_KEYS}
    out.with_suffix(".summary.json").write_text(json.dumps(row, indent=2))
    return row


_INT = ("claims", "bad_claims", "stale_claims", "violations", "hedged_points", "plan_na_points", "raw_claims",
        "raw_ungrounded")
_FLOAT = ("accuracy", "citation_recall", "hallucination_rate", "quality", "cost_usd", "judge_cost_usd", "latency_ms")


def load_results(csv_path: Path) -> list[ScenarioResult]:
    """Rebuild a run's results from its CSV and answers file (the inverse of write_run, minus section scores,
    which the CSV does not hold)."""
    recs = {}
    answers = csv_path.with_suffix(".answers.jsonl")
    if answers.exists():
        recs = {r["id"]: r for r in map(json.loads, open(answers))}
    out = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            rec = recs.get(row["id"], {})
            r = ScenarioResult(row["id"], row["ok"] == "True", row.get("error", ""),
                               judged=row.get("judged", "True") == "True", models=row.get("models", ""),
                               judge_model=row.get("judge_model", ""), answer=rec.get("answer") or {},
                               judge=rec.get("judge") or {}, trace=rec.get("trace") or {})
            for k in _INT:
                setattr(r, k, int(float(row[k])) if row.get(k) not in (None, "") else 0)
            for k in _FLOAT:
                if row.get(k) not in (None, ""):
                    setattr(r, k, float(row[k]))
            r.calls = r.trace.get("calls", [])
            out.append(r)
    return out
