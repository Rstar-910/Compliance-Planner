"""Combine runs of the same configuration into one run: for each scenario, the first answer that was produced.

    python -m eval.merge reports/eval.csv reports/eval_a.csv reports/eval_b.csv [--force]

For re-running only the scenarios whose answers failed (e.g. a provider's rate limit) with `eval.run --ids`,
instead of repeating the whole run. The runs must have been made from the same code and configuration (same git
commit, configs and eval file); --force skips that check. The merged summary keeps the first run's details
and lists, under "merged_from", which run each scenario's answer came from. Grade any answers still unjudged
with `python -m eval.rejudge` afterwards.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.config import ROOT
from eval.runner import ScenarioResult, load_results, load_scenarios, summarize, write_run
from eval.scoring import SECTIONS, answer_items, point_scores, section_summary

SAME = ("git_commit", "config_sha256", "eval_file", "scenarios_sha256")


def merge(runs: list[Path]) -> tuple[list[ScenarioResult], dict[str, list[str]]]:
    """First produced answer per scenario, in run order; scenarios no run produced keep the first run's failure."""
    chosen: dict[str, ScenarioResult] = {}
    source: dict[str, str] = {}
    for path in runs:
        for r in load_results(path):
            if r.id not in chosen or (not chosen[r.id].ok and r.ok):
                chosen[r.id], source[r.id] = r, path.name
    by_run: dict[str, list[str]] = {}
    for i, name in source.items():
        by_run.setdefault(name, []).append(i)
    return list(chosen.values()), {k: sorted(v) for k, v in by_run.items()}


def _with_sections(results: list[ScenarioResult], scenarios: dict[str, dict]) -> None:
    """The CSV does not hold per-section scores: recompute them from the stored judge verdicts."""
    for r in results:
        if r.ok and r.judged and r.id in scenarios:
            s = section_summary(point_scores(scenarios[r.id], answer_items(r.answer), r.judge))
            r.sections = {sec: s[sec] for sec in SECTIONS}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m eval.merge", description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path, help="merged per-scenario CSV to write")
    ap.add_argument("runs", type=Path, nargs="+", help="per-scenario CSVs, earliest first")
    ap.add_argument("--force", action="store_true", help="merge even if the runs' code or configs differ")
    args = ap.parse_args(argv)
    runs = [p if p.is_absolute() else ROOT / p for p in args.runs]
    out = args.out if args.out.is_absolute() else ROOT / args.out
    metas = [json.loads(p.with_suffix(".summary.json").read_text()) for p in runs]
    first = metas[0]
    for p, m in zip(runs[1:], metas[1:], strict=True):
        diff = [k for k in SAME if (m.get("run") or {}).get(k) != (first.get("run") or {}).get(k)]
        if diff and not args.force:
            sys.exit(f"error: {p.name} differs from {runs[0].name} in {', '.join(diff)} (use --force to merge anyway)")
    results, by_run = merge(runs)
    eval_file = (first.get("run") or {}).get("eval_file", "eval/scenarios.jsonl")
    scen_list = [s for s in load_scenarios(ROOT / eval_file, "all") if s["id"] in {r.id for r in results}]
    order = {s["id"]: n for n, s in enumerate(scen_list)}
    results.sort(key=lambda r: order.get(r.id, len(order)))
    _with_sections(results, {s["id"]: s for s in scen_list})
    extra = {k: first[k] for k in ("models", "judge", "run") if k in first}
    extra["eval_spend_usd"] = round(sum(m.get("eval_spend_usd", 0.0) for m in metas), 6)
    extra["merged_from"] = [{"file": name, "ids": ids} for name, ids in by_run.items()]
    row = write_run(out, summarize(results), scen_list, extra)
    failed = [r.id for r in results if not r.ok]
    print(f"merged {len(results)} scenarios from {len(runs)} runs into {out.name}; "
          f"answered {row['ok']}, failed {', '.join(failed) or 'none'}, unjudged {row['unjudged']}")


if __name__ == "__main__":
    main()
