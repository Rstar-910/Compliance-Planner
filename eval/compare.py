"""Compare two eval runs scenario by scenario.

    python -m eval.compare reports/before.csv reports/after.csv

Only scenarios answered and judged in both runs are compared, so the two means are over the same questions.
For each metric it prints both means and the paired difference (after - before) with a 95% bootstrap interval;
an interval that excludes 0 is marked "*". Then the same by split and by category, the hedging rate and the
score per section (recomputed from the stored judge verdicts in <run>.answers.jsonl, so older runs get them too),
and the scenarios whose quality moved the most. It warns when the two runs were graded by different judges.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from eval.scoring import SECTIONS, answer_items, point_scores, section_summary
from eval.stats import bootstrap_mean_ci, paired_diff_ci

METRICS = ("quality", "accuracy", "citation_recall", "hallucination_rate", "cost_usd", "latency_ms")


def load_run(csv_path: Path) -> dict[str, dict]:
    """id -> row, for scenarios that were answered and judged."""
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        if r.get("ok") == "True" and r.get("judged", "True") == "True":
            out[r["id"]] = {**r, **{m: float(r[m]) for m in METRICS if r.get(m) not in (None, "")}}
    return out


def load_verdicts(csv_path: Path) -> dict[str, dict]:
    """id -> {"answer", "judge"} from the run's answers file, if it was kept."""
    path = csv_path.with_suffix(".answers.jsonl")
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        rec = json.loads(line)
        if rec.get("ok") and rec.get("judge"):
            out[rec["id"]] = rec
    return out


def section_stats(ids: list[str], verdicts: dict[str, dict], scenarios: dict[str, dict]) -> dict | None:
    """Hedging and per-section scores over the given scenarios, or None if any verdict is missing."""
    points = []
    for i in ids:
        rec = verdicts.get(i)
        if rec is None or i not in scenarios:
            return None
        points += point_scores(scenarios[i], answer_items(rec["answer"]), rec["judge"])
    s = section_summary(points)
    return {"hedged": s["hedged"], "plan_na_points": s["plan_na_points"],
            **{sec: (s[sec][1] / s[sec][0] if s[sec][0] else None) for sec in SECTIONS},
            "n_points": {sec: s[sec][0] for sec in SECTIONS}}


def _fmt(x: float, metric: str) -> str:
    if metric == "cost_usd":
        return f"{x:.4f}"
    if metric == "latency_ms":
        return f"{x / 1000:.1f}s"
    return f"{x:.3f}"


def _diff_line(label: str, a: list[float], b: list[float], metric: str) -> str:
    d, lo, hi = paired_diff_ci(a, b)
    star = "*" if lo > 0 or hi < 0 else " "
    _, alo, ahi = bootstrap_mean_ci(a)
    _, blo, bhi = bootstrap_mean_ci(b)
    if metric == "latency_ms":
        diff = f"{d / 1000:+.1f}s [{lo / 1000:+.1f}, {hi / 1000:+.1f}]"
    elif metric == "cost_usd":
        diff = f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]"
    else:
        diff = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    return (f"  {label:<20} {_fmt(sum(a) / len(a), metric):>8} {_fmt(sum(b) / len(b), metric):>8}   "
            f"{diff} {star}")


def compare(before: Path, after: Path, scenarios_path: Path, moved: float = 0.1) -> str:
    a_run, b_run = load_run(before), load_run(after)
    scenarios = {}
    for line in scenarios_path.read_text().splitlines():
        if line.strip():
            sc = json.loads(line)
            scenarios[sc["id"]] = sc
    ids = sorted(set(a_run) & set(b_run))
    if not ids:
        return "no scenario was answered and judged in both runs"
    only = sorted(set(a_run) ^ set(b_run))
    out = [f"before: {before}  ({len(a_run)} judged)", f"after:  {after}  ({len(b_run)} judged)",
           f"paired over {len(ids)} scenarios" + (f"; left out (judged in one run only): {', '.join(only)}"
                                                  if only else ""),
           ""]
    mixed = [i for i in ids if a_run[i].get("judge_model") != b_run[i].get("judge_model")]
    if mixed:
        judges = sorted({(a_run[i].get("judge_model"), b_run[i].get("judge_model")) for i in mixed})
        out += [f"WARNING: {len(mixed)} scenarios were graded by different judges "
                f"({'; '.join(f'{x} -> {y}' for x, y in judges)}): the differences below mix the pipeline change "
                "with the judge change.", ""]
    out.append(f"  {'metric':<20} {'before':>8} {'after':>8}   after-before [95% CI]   (* = excludes 0)")
    for m in METRICS:
        if all(m in a_run[i] and m in b_run[i] for i in ids):
            out.append(_diff_line(m, [a_run[i][m] for i in ids], [b_run[i][m] for i in ids], m))

    sa = section_stats(ids, load_verdicts(before), scenarios)
    sb = section_stats(ids, load_verdicts(after), scenarios)
    if sa and sb:
        out += ["", "  key points by section (mean score; n points)"]
        for sec in SECTIONS:
            if sa["n_points"][sec]:
                out.append(f"  {sec:<20} {sa[sec]:>8.3f} {sb[sec]:>8.3f}   n={sa['n_points'][sec]}")
        out.append(f"  {'hedged (of plan+na)':<20} {sa['hedged']:>8} {sb['hedged']:>8}   "
                   f"of {sa['plan_na_points']} points stated as open questions instead")
    else:
        out += ["", "  (section scores need both runs' .answers.jsonl with judge verdicts)"]

    def groups(key):
        g: dict[str, list[str]] = {}
        for i in ids:
            vals = scenarios.get(i, {}).get(key, "?")
            for v in (vals if isinstance(vals, list) else [vals]):
                g.setdefault(str(v), []).append(i)
        return g

    for key, title in (("split", "by split"), ("category", "by category")):
        g = groups(key)
        out += ["", f"  quality {title}"]
        for name in sorted(g):
            gi = g[name]
            d, lo, hi = paired_diff_ci([a_run[i]["quality"] for i in gi], [b_run[i]["quality"] for i in gi])
            qa = sum(a_run[i]["quality"] for i in gi) / len(gi)
            qb = sum(b_run[i]["quality"] for i in gi) / len(gi)
            star = "*" if lo > 0 or hi < 0 else " "
            out.append(f"  {name:<20} {qa:>8.3f} {qb:>8.3f}   {d:+.3f} [{lo:+.3f}, {hi:+.3f}] {star} n={len(gi)}")

    deltas = sorted((b_run[i]["quality"] - a_run[i]["quality"], i) for i in ids)
    worse = [(d, i) for d, i in deltas if d <= -moved]
    better = [(d, i) for d, i in reversed(deltas) if d >= moved]
    for title, rows in ((f"regressions (quality down >= {moved})", worse),
                        (f"improvements (quality up >= {moved})", better)):
        out += ["", f"  {title}: {len(rows)}"]
        for d, i in rows:
            out.append(f"    {i:<6} {a_run[i]['quality']:.3f} -> {b_run[i]['quality']:.3f}  ({d:+.3f})")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m eval.compare", description=__doc__.split("\n\n")[0])
    ap.add_argument("before", type=Path, help="per-scenario CSV of the earlier run")
    ap.add_argument("after", type=Path, help="per-scenario CSV of the later run")
    ap.add_argument("--scenarios", type=Path, default=Path("eval/scenarios.jsonl"))
    ap.add_argument("--moved", type=float, default=0.1, help="quality change that lists a scenario as moved")
    args = ap.parse_args(argv)
    print(compare(args.before, args.after, args.scenarios, args.moved))


if __name__ == "__main__":
    main()
