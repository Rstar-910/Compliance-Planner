"""Calibrate the judge against a fixed set of hand grades.

    python -m eval.calibrate                     # the judge verdicts stored with the set (no API calls)
    python -m eval.calibrate --judge MODEL       # grade the same answers again with MODEL, then compare

eval/judge_calibration.jsonl holds 32 key points from the Phase 4 baseline answers (21 scenarios), each graded by
hand on the judge's scale (1 covered, 0.5 partly or wrong section, 0 not covered). The points were drawn at random
by `eval.handcheck sample`. All 32 were graded by Claude reading the answer against the key; 7 of them were also
graded by the project's author. Each line is one scenario in the answers-file format: {"id", "ok", "answer", "judge",
"judge_model", "points"}, where "judge" is the verdict of the judge used for the reported runs (GPT-OSS-120B on
Groq) and "points" are the graded key points: {"n", "point", "section", "grades": {grader: value}, "note"}.

For each grader it reports exact agreement, covered-vs-not agreement, both means, and the judge's bias (mean of
judge - human) with a 95% bootstrap interval over points: a positive bias means the judge is more lenient.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from eval.handcheck import judge_value
from eval.scoring import answer_items
from eval.stats import bootstrap_mean_ci

ROOT = Path(__file__).resolve().parent.parent
CALIBRATION = ROOT / "eval/judge_calibration.jsonl"


def load(path: Path = CALIBRATION) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def pairs(calibration: list[dict], verdicts: dict[str, dict], scenarios: dict[str, dict]) -> dict[str, list]:
    """grader -> [(judge value, human value)] for every graded point the verdicts cover. A point is skipped if the
    scenario key changed since it was graded (its text is no longer key point n)."""
    out: dict[str, list] = {}
    for rec in calibration:
        verdict = verdicts.get(rec["id"])
        key = scenarios.get(rec["id"], {}).get("must_include", [])
        if verdict is None:
            continue
        ids = {i["id"] for i in answer_items(rec["answer"])}
        by_n = {int(p.get("n", 0)): p for p in verdict.get("points", []) if isinstance(p, dict)}
        for pt in rec["points"]:
            if pt["n"] > len(key) or key[pt["n"] - 1]["point"] != pt["point"]:
                continue
            j = judge_value(by_n.get(pt["n"], {}), ids)
            for grader, h in pt["grades"].items():
                out.setdefault(grader, []).append((j, float(h)))
    return out


def report(by_grader: dict[str, list]) -> dict[str, dict]:
    out = {}
    for grader, ps in sorted(by_grader.items()):
        bias, lo, hi = bootstrap_mean_ci([j - h for j, h in ps])
        out[grader] = {"points": len(ps),
                       "exact_agreement": round(sum(j == h for j, h in ps) / len(ps), 3),
                       "covered_vs_not_agreement": round(sum((j > 0) == (h > 0) for j, h in ps) / len(ps), 3),
                       "judge_mean": round(sum(j for j, _ in ps) / len(ps), 3),
                       "human_mean": round(sum(h for _, h in ps) / len(ps), 3),
                       "bias": round(bias, 3), "bias_ci95": [round(lo, 3), round(hi, 3)],
                       "judge_more_lenient": sum(j > h for j, h in ps),
                       "judge_stricter": sum(j < h for j, h in ps)}
    return out


def format_report(title: str, rep: dict[str, dict]) -> str:
    lines = [title, f"  {'grader':<8} {'points':>6} {'exact':>6} {'cov/not':>7} {'judge':>6} {'human':>6}   "
                    f"{'bias (judge-human) [95% CI]':<30} lenient stricter"]
    for g, r in rep.items():
        lines.append(f"  {g:<8} {r['points']:>6} {r['exact_agreement']:>6.0%} {r['covered_vs_not_agreement']:>7.0%} "
                     f"{r['judge_mean']:>6.2f} {r['human_mean']:>6.2f}   "
                     f"{r['bias']:+.2f} [{r['bias_ci95'][0]:+.2f}, {r['bias_ci95'][1]:+.2f}]{'':<15}"
                     f"{r['judge_more_lenient']:>7} {r['judge_stricter']:>8}")
    return "\n".join(lines)


async def regrade(calibration: list[dict], model: str, budget_usd: float) -> dict[str, dict]:
    """Grade the calibration answers again with `model` (one judge call per scenario)."""
    from app.config import settings
    from app.llm.budget import BudgetLedger
    from app.runtime import build_runtime
    from eval.runner import judge

    scenarios = _scenarios()
    rt = build_runtime(settings().model_copy(update={"max_queue_wait_s": 300}), ledger=BudgetLedger(budget_usd))
    sem = asyncio.Semaphore(3)

    async def one(rec):
        async with sem:
            verdict, _ = await judge(rt, model, scenarios[rec["id"]], answer_items(rec["answer"]))
            return rec["id"], verdict

    try:
        got = await asyncio.gather(*[one(r) for r in calibration if r["id"] in scenarios])
    finally:
        await rt.router.aclose()
    return {i: v for i, v in got if v is not None}


def _scenarios() -> dict[str, dict]:
    return {s["id"]: s for s in map(json.loads, open(ROOT / "eval/scenarios.jsonl"))}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m eval.calibrate", description=__doc__.split("\n\n")[0])
    ap.add_argument("--judge", help="grade the set again with this judge model (API calls); default: stored verdicts")
    ap.add_argument("--budget-usd", type=float, default=0.3)
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    args = ap.parse_args(argv)
    cal = load()
    if args.judge:
        verdicts, title = asyncio.run(regrade(cal, args.judge, args.budget_usd)), f"judge {args.judge} (re-graded now)"
    else:
        models = sorted({r.get("judge_model", "?") for r in cal})
        verdicts, title = {r["id"]: r["judge"] for r in cal}, f"judge {', '.join(models)} (stored verdicts)"
    rep = report(pairs(cal, verdicts, _scenarios()))
    print(json.dumps(rep, indent=2) if args.json else format_report(title, rep))


if __name__ == "__main__":
    main()
