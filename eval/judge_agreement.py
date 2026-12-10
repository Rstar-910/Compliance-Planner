"""Measure judge reliability: grade the same saved answers with two judge models and compare.

    python -m eval.judge_agreement reports/eval.answers.jsonl --judges nv-nemotron-super nv-minimax-flash

Reports each judge's accuracy and the per-key-point agreement (covered / not covered).
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from app.config import settings
from app.llm.budget import BudgetLedger
from app.runtime import build_runtime
from eval import scoring
from eval.runner import judge

ROOT = Path(__file__).resolve().parent.parent


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("answers")
    ap.add_argument("--judges", nargs=2, required=True)
    ap.add_argument("--budget-usd", type=float, default=0.5)
    args = ap.parse_args()
    scen = {json.loads(line)["id"]: json.loads(line) for line in open(ROOT / "eval/scenarios.jsonl")}
    rows = [json.loads(line) for line in open(args.answers) if json.loads(line)["ok"]]
    s = settings().model_copy(update={"max_queue_wait_s": 300})
    rt = build_runtime(s, ledger=BudgetLedger(args.budget_usd))
    sem = asyncio.Semaphore(3)

    async def grade(r, j):
        async with sem:
            sc = scen[r["id"]]
            det = scoring.deterministic_checks(sc, r["answer"], rt.index.pages)
            verdict, _ = await judge(rt, j, sc, det["items"])
            if verdict is None:
                return None
            ids = {i["id"] for i in det["items"]}
            cov = []
            for n in range(1, len(sc["must_include"]) + 1):
                p = next((x for x in verdict.get("points", []) if int(x.get("n", 0)) == n), {})
                cov.append(bool(p.get("evidence")) and str(p.get("evidence")) in ids)
            return scoring.combine(sc, det, verdict)["accuracy"], cov

    try:
        res = {j: await asyncio.gather(*[grade(r, j) for r in rows]) for j in args.judges}
    finally:
        await rt.router.aclose()
    a, b = args.judges
    agree = total = 0
    for x, y in zip(res[a], res[b], strict=False):
        if x is None or y is None:
            continue
        for u, v in zip(x[1], y[1], strict=False):
            total += 1
            agree += u == v
    for j in args.judges:
        accs = [x[0] for x in res[j] if x is not None]
        print(f"{j:20} judged {len(accs)}/{len(rows)}  mean accuracy {sum(accs) / max(1, len(accs)):.3f}")
    print(f"per-point agreement: {agree}/{total} = {agree / max(1, total):.1%}")


if __name__ == "__main__":
    asyncio.run(main())
