"""Optimizer search logic on a synthetic model set (quality is a known function of the models)."""

from app.config import Limits, ModelConfig, Price
from app.llm.types import BudgetExceeded
from eval.runner import ScenarioResult, summarize
from optimize.search import ModelSearch, stratified_dev_slice

STEPS = ["understand", "draft", "verify"]


def model(id_, price):
    return ModelConfig(id=id_, api="openai", base_url="http://x/v1", model=id_,
                       price_per_million_tokens=Price(input=price, output=price * 4), limits=Limits())


MODELS = {m.id: m for m in [model("tiny", 0.05), model("small", 0.2), model("mid", 1.0), model("big", 5.0)]}
STRENGTH = {"tiny": 0.2, "small": 0.6, "mid": 0.9, "big": 1.0, "skip": 0.95}
SCENARIOS = [{"id": f"s{i}", "category": [["plan", "not_allowed", "unsettled", "amended"][i % 4]], "scenario": "x",
              "must_include": [], "must_not_include": []} for i in range(20)]


class FakeEval:
    """Quality: draft dominates, understand matters a little, verify (or skip) barely."""

    def __init__(self, ledger_spend_per_answer=0.0, budget_error_after=None):
        self.calls = []
        self.spent = 0.0
        self.per_answer = ledger_spend_per_answer
        self.budget_error_after = budget_error_after
        self.cache = set()

    async def __call__(self, combo, subset):
        self.calls.append((dict(combo), len(subset)))
        if self.budget_error_after is not None and len(self.calls) > self.budget_error_after:
            raise BudgetExceeded("total", 1, 0)
        q = 0.6 * STRENGTH[combo["draft"]] + 0.3 * STRENGTH[combo["understand"]] + 0.1 * STRENGTH[combo["verify"]]
        results = []
        for s in subset:
            key = (tuple(sorted(combo.items())), s["id"])
            if key not in self.cache:          # mimic the response cache: only new answers cost money
                self.cache.add(key)
                self.spent += self.per_answer
            calls = [{"step": st, "model": m, "in": 3000 if st == "draft" else 800, "out": 600, "cached": False}
                     for st, m in combo.items() if m != "skip"]
            cost = sum(MODELS[c["model"]].cost(c["in"], c["out"]) for c in calls)
            results.append(ScenarioResult(s["id"], True, quality=q, accuracy=q, cost_usd=cost,
                                          latency_ms=1000, calls=calls, judge_cost_usd=0.001))
        return summarize(results)


async def test_finds_cheapest_combo_meeting_bar():
    fe = FakeEval()
    search = ModelSearch(MODELS, STEPS, {"verify"}, fe, spent=lambda: fe.spent, budget_usd=100, min_quality=0.85)
    res = await search.run(SCENARIOS)
    assert res.met_bar
    # draft needs >= mid; understand can drop to... q = .6*.9 + .3*s_a + .1*s_v >= .85 -> understand mid, verify skip/tiny
    assert res.selected["draft"] == "mid"
    q = 0.6 * STRENGTH[res.selected["draft"]] + 0.3 * STRENGTH[res.selected["understand"]] + 0.1 * STRENGTH[res.selected["verify"]]
    assert q >= 0.85
    statuses = {t.status for t in search.trials}
    assert "reference" in statuses and "pruned" in statuses and "passed" in statuses
    # far fewer evaluations than the 4*4*5 = 80 combinations
    assert len(fe.calls) < 20


async def test_stops_cleanly_when_budget_runs_out():
    fe = FakeEval(budget_error_after=2)
    search = ModelSearch(MODELS, STEPS, {"verify"}, fe, spent=lambda: fe.spent, budget_usd=100, min_quality=0.85)
    res = await search.run(SCENARIOS)
    assert any(t.status == "budget_exhausted" for t in search.trials)
    assert res.selected  # best validated combo so far (the reference) is kept


async def test_skips_candidates_that_would_exceed_budget():
    fe = FakeEval(ledger_spend_per_answer=0.01)
    # reference costs 20 * 0.01 = 0.2; leave almost nothing for the rest
    search = ModelSearch(MODELS, STEPS, {"verify"}, fe, spent=lambda: fe.spent, budget_usd=0.2001, min_quality=0.85)
    await search.run(SCENARIOS)
    assert any(t.status == "skipped_budget" for t in search.trials)
    assert fe.spent <= 0.2001 + 1e-9


async def test_reference_below_bar_is_reported():
    fe = FakeEval()
    search = ModelSearch(MODELS, STEPS, {"verify"}, fe, spent=lambda: fe.spent, budget_usd=100, min_quality=1.01)
    res = await search.run(SCENARIOS)
    assert not res.met_bar and res.selected == {s: "big" for s in STEPS}


def test_dev_slice_is_stratified():
    dev = stratified_dev_slice(SCENARIOS, 6)
    assert len(dev) == 6 and {d["category"][0] for d in dev} == {"plan", "not_allowed", "unsettled", "amended"}


def test_fallbacks_order_by_observed_quality():
    fe = FakeEval()
    search = ModelSearch(MODELS, STEPS, {"verify"}, fe, spent=lambda: 0, budget_usd=100, min_quality=0.85)
    import asyncio
    res = asyncio.run(search.run(SCENARIOS))
    sel = search.fallbacks(res.selected)
    assert sel["draft"].model == res.selected["draft"] and sel["draft"].fallbacks[0] == "big"


async def test_skips_candidates_that_would_exceed_daily_token_quota():
    fe = FakeEval()
    search = ModelSearch(MODELS, STEPS, {"verify"}, fe, spent=lambda: fe.spent, budget_usd=100, min_quality=0.85,
                         quota=lambda m: 1000 if m == "mid" else float("inf"))
    await search.run(SCENARIOS)
    assert any(t.status == "skipped_quota" and "mid" in t.note for t in search.trials)
    assert all("mid" not in t.combo.values() for t in search.trials if t.status in ("passed", "promoted"))


async def test_daily_quota_on_one_candidate_skips_it_and_the_search_continues():
    # seen in a real run: one free-tier model hit its daily cap and the whole search used to stop
    class Quota(Exception):
        pass

    class QuotaEval(FakeEval):
        async def __call__(self, combo, subset):
            if "small" in combo.values():
                self.calls.append((dict(combo), len(subset)))
                raise Quota("daily quota")
            return await super().__call__(combo, subset)

    fe = QuotaEval()
    search = ModelSearch(MODELS, STEPS, {"verify"}, fe, spent=lambda: fe.spent, budget_usd=100, min_quality=0.85,
                         stop_exceptions=(BudgetExceeded, Quota))
    res = await search.run(SCENARIOS)
    assert res.interrupted == ""                                          # not stopped
    assert any(t.status == "skipped_quota" and "small" in t.combo.values() for t in search.trials)
    tried_after = [t for t in search.trials if t.status in ("pruned", "promoted", "passed", "failed")]
    assert tried_after and all("small" not in t.combo.values() for t in tried_after)
    assert "small" not in res.selected.values()


async def test_budget_running_out_still_stops_the_search():
    class Broke(FakeEval):
        async def __call__(self, combo, subset):
            if len(self.calls) >= 1:   # reference completes, then the money runs out
                self.calls.append((dict(combo), len(subset)))
                raise BudgetExceeded("total", 1.0, 0.0)
            return await super().__call__(combo, subset)

    fe = Broke()
    search = ModelSearch(MODELS, STEPS, {"verify"}, fe, spent=lambda: 0, budget_usd=100, min_quality=0.85)
    res = await search.run(SCENARIOS)
    assert res.interrupted == "budget_exhausted" and res.selected == {s: "big" for s in STEPS}


def test_selected_yaml_round_trips_in_guide_format(tmp_path):
    import csv

    import yaml

    from app.config import StepSelection, load_selection
    from optimize.search import Trial, write_report, write_selected
    sel = {"understand": StepSelection(model="small", fallbacks=["mid", "big"]),
           "draft": StepSelection(model="big", fallbacks=["mid"]),
           "verify": StepSelection(model="skip")}
    chosen = Trial(combo={"understand": "small", "draft": "big", "verify": "skip"}, stage="full", status="passed",
                   n=20, quality=0.84, accuracy=0.8, hallucination_rate=0.03, cost_per_answer=0.006,
                   p50_latency_ms=5200, p95_latency_ms=9100)
    path = tmp_path / "selected.yaml"
    write_selected(path, sel, 0.8, chosen, {"judge": {"primary": "j"}})
    data = yaml.safe_load(path.read_text())
    assert data["steps"] == {"understand": "small", "draft": "big", "verify": "skip"}
    assert data["fallbacks"] == {"understand": ["mid", "big"], "draft": ["mid"]}
    assert data["metrics"]["quality"] == 0.84 and data["min_quality"] == 0.8 and "generated_at" in data
    loaded = load_selection(path, MODELS, STEPS)
    assert loaded["understand"].chain[:3] == ["small", "mid", "big"] and loaded["verify"].model == "skip"

    rep = tmp_path / "optimize.csv"
    write_report(rep, [chosen], STEPS, 0.8)
    rows = list(csv.DictReader(open(rep)))
    assert list(rows[0])[:12] == ["understand", "draft", "verify", "quality", "accuracy", "hallucination_rate",
                                  "cost_per_answer_usd", "p50_ms", "p95_ms", "scenarios_run", "search_cost_usd",
                                  "passed"]
    assert rows[0]["passed"] == "True"
