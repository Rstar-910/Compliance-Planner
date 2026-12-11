"""Grade the answers an earlier `evaluate` run left unjudged, without generating new answers.

    python -m eval.rejudge reports/eval.csv [--budget-usd 0.3]

A run can leave answers unjudged when the judge's rate limit or quota runs out; they are then left out of the
means. This re-scores every stored answer: answers that were judged keep their verdict (and the tool checks that
it reproduces the stored scores), and unjudged ones are graded now by the run's own judge (the same panel rule:
the alternate judge for answers drafted by the primary judge's family). Then it rewrites <run>.csv,
.answers.jsonl and .summary.json in place, recording which scenarios were graded later and by whom.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from app.config import ROOT, settings
from app.llm.budget import BudgetLedger
from eval import scoring
from eval.runner import ScenarioResult, judge, load_results, load_scenarios, summarize, write_run

log = logging.getLogger("eval")


def _apply(r: ScenarioResult, scores: dict) -> None:
    for k in ("judged", "accuracy", "citation_recall", "hallucination_rate", "quality", "claims", "bad_claims",
              "stale_claims", "violations", "hedged_points", "plan_na_points", "sections"):
        setattr(r, k, scores[k])


async def rejudge(rt, panel, results: list[ScenarioResult], scenarios: dict[str, dict]) -> list[str]:
    """Re-score all answers in place; grade the unjudged ones. Returns the ids graded now."""
    graded = []
    for r in results:
        sc = scenarios.get(r.id)
        if not r.ok or sc is None:
            continue
        det = scoring.deterministic_checks(sc, r.answer, rt.index.pages)
        if r.judged:
            scores = scoring.combine(sc, det, r.judge)
            if abs(scores["quality"] - r.quality) > 1e-3:
                log.warning("%s: stored quality %.4f does not reproduce (%.4f): the index or the scoring changed "
                            "since the run; keeping the recomputed scores", r.id, r.quality, scores["quality"])
            _apply(r, scores)
            continue
        draft = next((m["model"] for m in r.answer.get("usage", {}).get("models", []) if m["step"] == "draft"), None)
        model = panel.pick(draft)
        verdict, cost = await judge(rt, model, sc, det["items"], attempts=panel.attempts)
        r.judge_cost_usd += cost
        if verdict is None:
            log.warning("%s: still unjudged (%s failed again)", r.id, model)
            continue
        _apply(r, scoring.combine(sc, det, verdict))
        r.judge, r.judge_model = verdict, model
        graded.append(r.id)
    return graded


def main(argv: list[str] | None = None) -> None:
    from app.cli import _judge_panel, _setup_logging
    from app.runtime import build_runtime

    _setup_logging()
    ap = argparse.ArgumentParser(prog="python -m eval.rejudge", description=__doc__.split("\n\n")[0])
    ap.add_argument("run", type=Path, help="the run's per-scenario CSV, e.g. reports/eval.csv")
    ap.add_argument("--budget-usd", type=float, default=0.3, help="hard cap on judge spend")
    args = ap.parse_args(argv)
    run = args.run if args.run.is_absolute() else ROOT / args.run
    old = json.loads(run.with_suffix(".summary.json").read_text())
    results = load_results(run)
    eval_file = (old.get("run") or {}).get("eval_file", "eval/scenarios.jsonl")
    scen_list = [s for s in load_scenarios(ROOT / eval_file, "all") if s["id"] in {r.id for r in results}]
    rt = build_runtime(settings().model_copy(update={"max_queue_wait_s": 300}), ledger=BudgetLedger(args.budget_usd))
    j = old.get("judge") or {}
    panel = _judge_panel(rt.router.models, settings().pipeline_path, j.get("primary"), j.get("alternate"))

    async def go():
        try:
            return await rejudge(rt, panel, results, {s["id"]: s for s in scen_list})
        finally:
            await rt.router.aclose()

    graded = asyncio.run(go())
    extra = {k: old[k] for k in ("models", "judge", "run") if k in old}
    extra["eval_spend_usd"] = round(old.get("eval_spend_usd", 0.0) + rt.ledger.spent_usd, 6)
    later = old.get("graded_later", []) + ([{"ids": graded, "judge": panel.primary,
                                            "at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                                            "spend_usd": round(rt.ledger.spent_usd, 6)}] if graded else [])
    if later:
        extra["graded_later"] = later
    row = write_run(run, summarize(results), scen_list, extra)
    still = [r.id for r in results if r.ok and not r.judged]
    print(f"graded now: {', '.join(graded) or 'none'}; still unjudged: {', '.join(still) or 'none'}")
    print(f"quality {row['quality']:.4f} {row['ci95']['quality']}  accuracy {row['accuracy']:.4f}  "
          f"hallucination {row['hallucination_rate']:.4f}  ({row['n'] - row['unjudged']}/{row['n']} judged)")


if __name__ == "__main__":
    main()
