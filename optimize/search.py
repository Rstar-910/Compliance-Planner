"""Model search: pick the cheapest model per pipeline step that keeps eval quality >= a bar.

Search space: one model per step (understand, draft, verify; verify may also be "skip"), i.e.
models^steps combinations - too many to test exhaustively. Strategy:

1. Reference: the strongest combination (priciest model on every step) on the full eval set.
   This is the "before" cost and gives token counts per step, so the cost of any other
   combination can be *predicted* from prices without running it.
2. Coordinate descent: steps ordered by their share of the reference cost (biggest saving
   first). For each step, try cheaper models for that step only, cheapest first, keeping the
   other steps at the current best choice. Each candidate goes through successive halving:
     a. dev slice (6 stratified scenarios): prune if quality + 1 standard error < bar;
     b. survivors run on the full set (the dev answers are cached, so they cost nothing again).
   The first candidate that passes on the full set is the cheapest for that step: accept it.
3. Money: a dedicated ledger with a hard cap (--budget-usd) covers pipeline *and* judge calls.
   Before each stage the predicted cost is checked against what is left; if it does not fit
   the candidate is skipped. If the cap is hit mid-run the search stops and keeps the best
   combination already validated on the full set. Responses are cached by (model, prompt),
   so combinations sharing an upstream step never pay for it twice, and re-runs are cheap.

Outputs: config/selected.yaml (model + ordered fallbacks per step) and reports/optimize.csv
(every combination tried, with quality, hallucination rate, cost/answer, p50/p95 latency).
"""
from __future__ import annotations

import csv
import logging
import math
import statistics
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import yaml

from app.config import ModelConfig, StepSelection
from app.llm.types import BudgetExceeded

log = logging.getLogger("optimize")

SKIP = "skip"
EvalFn = Callable[[dict[str, str], list[dict]], Awaitable["object"]]  # -> EvalSummary


@dataclass
class Trial:
    combo: dict[str, str]
    stage: str                  # dev | full
    status: str                 # reference | passed | failed | pruned | skipped_budget | budget_exhausted | error
    n: int = 0
    quality: float = 0.0
    accuracy: float = 0.0
    citation_recall: float = 0.0
    hallucination_rate: float = 0.0
    raw_hallucination_rate: float = 0.0
    cost_per_answer: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    predicted_cost_per_answer: float = 0.0
    search_spend_usd: float = 0.0
    note: str = ""


@dataclass
class SearchResult:
    selected: dict[str, str]
    reference: dict[str, str]
    trials: list[Trial] = field(default_factory=list)
    met_bar: bool = False
    interrupted: str = ""        # set when the run stopped early (budget or daily quota); rerun to resume


def stratified_dev_slice(scenarios: list[dict], k: int = 6) -> list[dict]:
    """Pick k scenarios covering every tag (round-robin over tags), deterministic."""
    by_tag: dict[str, list[dict]] = {}
    for s in scenarios:
        by_tag.setdefault(s["category"][0] if s.get("category") else "plan", []).append(s)
    out, seen = [], set()
    while len(out) < min(k, len(scenarios)):
        progressed = False
        for tag in sorted(by_tag):
            for s in by_tag[tag]:
                if s["id"] not in seen:
                    out.append(s)
                    seen.add(s["id"])
                    progressed = True
                    break
            if len(out) >= k:
                break
        if not progressed:
            break
    return out


class TokenProfile:
    """Average tokens per answer per step, measured on the reference run."""

    def __init__(self):
        self.tokens: dict[str, list[tuple[int, int]]] = {}
        self.judge_cost_per_scenario = 0.0

    def add_results(self, results) -> None:
        for r in results:
            per_step: dict[str, list[int]] = {}
            for c in r.calls:
                t = per_step.setdefault(c["step"], [0, 0])
                t[0] += c["in"]
                t[1] += c["out"]
            for step, (i, o) in per_step.items():
                self.tokens.setdefault(step, []).append((i, o))

    def tokens_by_model(self, combo: dict[str, str], n: int, margin: float = 1.25) -> dict[str, float]:
        """Predicted tokens each model will consume for n answers with this combination."""
        need: dict[str, float] = {}
        for step, model in combo.items():
            if model == SKIP or step not in self.tokens:
                continue
            per = statistics.fmean(t[0] + t[1] for t in self.tokens[step])
            need[model] = need.get(model, 0.0) + per * n * margin
        return need

    def predict(self, combo: dict[str, str], models: dict[str, ModelConfig], margin: float = 1.25) -> float:
        cost = 0.0
        for step, model in combo.items():
            if model == SKIP or step not in self.tokens:
                continue
            ins = statistics.fmean(t[0] for t in self.tokens[step])
            outs = statistics.fmean(t[1] for t in self.tokens[step])
            cost += models[model].cost(ins, outs)
        return cost * margin


class ModelSearch:
    def __init__(self, models: dict[str, ModelConfig], steps: list[str], optional_steps: set[str],
                 evaluate: EvalFn, spent: Callable[[], float], budget_usd: float, min_quality: float,
                 dev_size: int = 6, reference_model: str | None = None,
                 unhealthy: dict[str, str] | None = None,
                 quota: Callable[[str], float] | None = None,
                 stop_exceptions: tuple = (BudgetExceeded,)):
        self.unhealthy = unhealthy or {}
        self.models = {k: v for k, v in models.items() if v.available and k not in self.unhealthy}
        self.reference_model = reference_model
        self.quota = quota or (lambda m: float("inf"))   # tokens left under a model's daily cap
        self.stop_exceptions = stop_exceptions
        if not self.models:
            why = (f"every model failed its health probe: {', '.join(self.unhealthy)}" if self.unhealthy
                   else "no configured model has its API key set")
            raise ValueError(f"nothing to search: {why}")
        self.steps = steps
        self.optional = optional_steps
        self.evaluate = evaluate
        self.spent = spent
        self.budget = budget_usd
        self.bar = min_quality
        self.dev_size = dev_size
        self.profile = TokenProfile()
        self.trials: list[Trial] = []
        self.out_of_quota: set[str] = set()   # candidate models whose provider daily quota ran out

    # ---------------------------------------------------------------- helpers
    def _price(self, m: str) -> float:
        p = self.models[m].price_per_million_tokens
        return p.input + 3 * p.output  # outputs ~ 1/3 of inputs in this pipeline; only used for ordering

    def _remaining(self) -> float:
        return self.budget - self.spent()

    def _record(self, combo, stage, status, summary=None, predicted=0.0, note="") -> Trial:
        t = Trial(dict(combo), stage, status, predicted_cost_per_answer=round(predicted, 6),
                  search_spend_usd=round(self.spent(), 6), note=note)
        if summary is not None:
            for k in ("n", "quality", "accuracy", "citation_recall", "hallucination_rate",
                      "raw_hallucination_rate", "cost_per_answer", "p50_latency_ms", "p95_latency_ms"):
                setattr(t, k, round(getattr(summary, k), 6) if isinstance(getattr(summary, k), float)
                        else getattr(summary, k))
        self.trials.append(t)
        log.info("%-6s %-16s q=%.3f cost/ans=$%.5f spent=$%.4f %s", stage, status, t.quality,
                 t.cost_per_answer, t.search_spend_usd, combo)
        return t

    def _stage_cost(self, combo, n) -> float:
        return n * (self.profile.predict(combo, self.models) + self.profile.judge_cost_per_scenario * 1.25)

    def _stopped(self, result, combo, stage, e, pred=0.0) -> SearchResult:
        status = "budget_exhausted" if isinstance(e, BudgetExceeded) else "quota_exhausted"
        self._record(combo, stage, status, predicted=pred, note=str(e)[:200])
        result.interrupted = status
        return result

    def _quota_problem(self, combo, n) -> str | None:
        for m, need in self.profile.tokens_by_model(combo, n).items():
            left = self.quota(m)
            if need > left:
                return f"{m} needs ~{need:,.0f} tokens, {left:,.0f} left today"
        return None

    @staticmethod
    def _ucb(summary) -> float:
        qs = [r.quality if r.ok else 0.0 for r in summary.results]
        if len(qs) < 2:
            return summary.quality
        return summary.quality + statistics.stdev(qs) / math.sqrt(len(qs))

    # ---------------------------------------------------------------- search
    async def run(self, scenarios: list[dict]) -> SearchResult:
        dev = stratified_dev_slice(scenarios, self.dev_size)
        for m, why in self.unhealthy.items():
            self._record({s: m for s in self.steps}, "probe", "unavailable", note=why[:200])
        strongest = self.reference_model if self.reference_model in self.models else max(self.models, key=self._price)
        reference = {s: strongest for s in self.steps}
        current = dict(reference)
        result = SearchResult(selected=dict(current), reference=reference)

        try:
            ref = await self.evaluate(reference, scenarios)
        except self.stop_exceptions as e:
            result.trials = self.trials
            return self._stopped(result, reference, "full", e)
        self.profile.add_results([r for r in ref.results if r.ok])
        self.profile.judge_cost_per_scenario = ref.judge_cost_usd / max(1, ref.n)
        ok = ref.quality >= self.bar
        self._record(reference, "full", "reference", ref, self.profile.predict(reference, self.models),
                     note="meets bar" if ok else "reference below bar")
        result.met_bar = ok
        if not ok:
            log.warning("strongest combination scores %.3f < bar %.3f; keeping it", ref.quality, self.bar)
            return result

        # biggest cost share first
        share = {s: self.profile.predict({s: current[s]}, self.models) for s in self.steps}
        for step in sorted(self.steps, key=lambda s: -share[s]):
            base_cost = self.profile.predict(current, self.models)
            cands = [m for m in self.models if m != current[step]]
            if step in self.optional:
                cands.append(SKIP)
            options = []
            for m in cands:
                combo = {**current, step: m}
                pred = self.profile.predict(combo, self.models)
                if pred < base_cost:
                    options.append((pred, m, combo))
            for pred, cand, combo in sorted(options, key=lambda x: x[0]):
                if cand in self.out_of_quota:
                    self._record(combo, "dev", "skipped_quota", predicted=pred, note=f"{cand}: daily quota used up")
                    continue
                # stage a: dev slice
                q = self._quota_problem(combo, len(dev))
                if q:
                    self._record(combo, "dev", "skipped_quota", predicted=pred, note=q)
                    continue
                need = self._stage_cost(combo, len(dev))
                if need > self._remaining():
                    self._record(combo, "dev", "skipped_budget", predicted=pred,
                                 note=f"needs ~${need:.4f}, ${self._remaining():.4f} left")
                    continue
                try:
                    s_dev = await self.evaluate(combo, dev)
                except self.stop_exceptions as e:
                    if isinstance(e, BudgetExceeded):
                        return self._stopped(self._finish(result, current), combo, "dev", e, pred)
                    # One candidate's provider ran out of daily quota: skip that model, keep searching
                    # the others (a free-tier cap on one model must not end the whole search).
                    self.out_of_quota.add(cand)
                    self._record(combo, "dev", "skipped_quota", predicted=pred, note=str(e)[:200])
                    continue
                if self._ucb(s_dev) < self.bar:
                    self._record(combo, "dev", "pruned", s_dev, pred)
                    continue
                self._record(combo, "dev", "promoted", s_dev, pred)
                # stage b: full set (dev answers come from cache)
                q = self._quota_problem(combo, len(scenarios) - len(dev))
                if q:
                    self._record(combo, "full", "skipped_quota", predicted=pred, note=q)
                    continue
                need = self._stage_cost(combo, len(scenarios) - len(dev))
                if need > self._remaining():
                    self._record(combo, "full", "skipped_budget", predicted=pred,
                                 note=f"needs ~${need:.4f}, ${self._remaining():.4f} left")
                    continue
                try:
                    s_full = await self.evaluate(combo, scenarios)
                except self.stop_exceptions as e:
                    if isinstance(e, BudgetExceeded):
                        return self._stopped(self._finish(result, current), combo, "full", e, pred)
                    self.out_of_quota.add(cand)
                    self._record(combo, "full", "skipped_quota", predicted=pred, note=str(e)[:200])
                    continue
                if s_full.quality >= self.bar:
                    self._record(combo, "full", "passed", s_full, pred)
                    current = combo
                    break  # cheapest passing option for this step
                self._record(combo, "full", "failed", s_full, pred)
        return self._finish(result, current)

    def _finish(self, result: SearchResult, current: dict[str, str]) -> SearchResult:
        result.selected = dict(current)
        result.trials = self.trials
        return result

    # ---------------------------------------------------------------- outputs
    def fallbacks(self, selected: dict[str, str]) -> dict[str, StepSelection]:
        """Per step: chosen model, then other models ordered by the best quality they reached
        in that step (full-set runs), then the rest by capability proxy (price, high first)."""
        best_q: dict[tuple[str, str], float] = {}
        for t in self.trials:
            if t.stage == "full" and t.status in ("reference", "passed", "failed"):
                for step, m in t.combo.items():
                    best_q[(step, m)] = max(best_q.get((step, m), 0.0), t.quality)
        out = {}
        for step in self.steps:
            primary = selected[step]
            if primary == SKIP:
                out[step] = StepSelection(model=SKIP)
                continue
            others = [m for m in self.models if m != primary]
            others.sort(key=lambda m: (-best_q.get((step, m), -1), -self._price(m)))
            others += list(self.unhealthy)  # down during the search; may recover, so last resort
            out[step] = StepSelection(model=primary, fallbacks=others)
        return out


def write_selected(path: Path, selection: dict[str, StepSelection], min_quality: float,
                   chosen: Trial | None, extra: dict) -> None:
    """config/selected.yaml: chosen model per step, fallbacks, and the chosen combination's metrics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "min_quality": min_quality,
            "steps": {s: v.model for s, v in selection.items()},
            "fallbacks": {s: v.fallbacks for s, v in selection.items() if v.model != SKIP},
            "metrics": ({"quality": chosen.quality, "accuracy": chosen.accuracy,
                         "hallucination_rate": chosen.hallucination_rate,
                         "cost_per_answer_usd": chosen.cost_per_answer, "p50_ms": chosen.p50_latency_ms,
                         "p95_ms": chosen.p95_latency_ms, "scenarios_run": chosen.n} if chosen else None),
            "search": extra}
    path.write_text(yaml.safe_dump(data, sort_keys=False))


REPORT_COLUMNS = ["quality", "accuracy", "hallucination_rate", "cost_per_answer_usd", "p50_ms", "p95_ms",
                  "scenarios_run", "search_cost_usd", "passed",
                  # extra columns, after the guide's:
                  "stage", "status", "citation_recall", "raw_hallucination_rate",
                  "predicted_cost_per_answer_usd", "note"]


def write_report(path: Path, trials: list[Trial], steps: list[str], min_quality: float) -> None:
    """reports/optimize.csv: one row per combination tried (screening and full-set runs)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(steps) + REPORT_COLUMNS)
        for t in trials:
            passed = t.n > 0 and t.quality >= min_quality and t.status in ("reference", "passed", "promoted")
            w.writerow([t.combo.get(s, "") for s in steps] + [
                t.quality, t.accuracy, t.hallucination_rate, t.cost_per_answer, t.p50_latency_ms,
                t.p95_latency_ms, t.n, t.search_spend_usd, passed,
                t.stage, t.status, t.citation_recall, t.raw_hallucination_rate, t.predicted_cost_per_answer,
                t.note])
