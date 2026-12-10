"""Spot-check the judge by hand.

    python -m eval.handcheck sample reports/eval.answers.jsonl --n 40 --out reports/handcheck.csv
    # fill the `human_covered` column (1 / 0 / 0.5 for right content in the wrong section), then:
    python -m eval.handcheck score reports/handcheck.csv

`sample` draws key points at random (fixed seed) from judged answers and writes, for each, the point,
the judge's verdict, the answer item the judge named as evidence and the whole answer, so a person
can grade it without the tool. `score` reports agreement between the human and the judge.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from eval import scoring

ROOT = Path(__file__).resolve().parent.parent
COLS = ["row", "id", "n", "section", "point", "judge_covered", "judge_evidence", "judge_item",
        "answer", "human_covered", "notes"]


def judge_value(p: dict, ids: set[str]) -> float:
    ev = p.get("evidence")
    covered = (str(ev) in ids) if ev else bool(p.get("covered"))
    if not covered:
        return 0.0
    value = 1.0 if p.get("complete", True) is not False else 0.5
    return value if p.get("section_ok", True) else value / 2


def sample(answers: Path, n: int, seed: int, out: Path) -> None:
    scen = {s["id"]: s for s in map(json.loads, open(ROOT / "eval/scenarios.jsonl"))}
    pool = []
    for r in map(json.loads, open(answers)):
        if not r.get("ok") or not r.get("judge") or r["id"] not in scen:
            continue
        items = scoring.answer_items(r["answer"])
        by_id = {i["id"]: i for i in items}
        verdict = {int(p.get("n", 0)): p for p in r["judge"].get("points", []) if isinstance(p, dict)}
        text = "\n".join(f"{i['id']} [{i['section']}] {i['text']}" for i in items)
        for k, pt in enumerate(scen[r["id"]]["must_include"], 1):
            v = verdict.get(k, {})
            ev = str(v.get("evidence")) if v.get("evidence") else ""
            pool.append({"id": r["id"], "n": k, "section": pt["section"], "point": pt["point"],
                         "judge_covered": judge_value(v, set(by_id)), "judge_evidence": ev,
                         "judge_item": by_id[ev]["text"] if ev in by_id else "", "answer": text,
                         "human_covered": "", "notes": ""})
    rows = random.Random(seed).sample(pool, min(n, len(pool)))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for i, row in enumerate(rows, 1):
            w.writerow({"row": i, **row})
    print(f"wrote {len(rows)} of {len(pool)} judged key points to {out}")


def score(path: Path) -> dict:
    rows = [r for r in csv.DictReader(open(path)) if r["human_covered"].strip()]
    if not rows:
        raise SystemExit("no human grades yet: fill the human_covered column")
    pairs = [(float(r["judge_covered"]), float(r["human_covered"])) for r in rows]
    exact = sum(j == h for j, h in pairs)
    binary = sum((j > 0) == (h > 0) for j, h in pairs)
    lenient = sum(1 for j, h in pairs if j > h)      # judge gave credit the human did not
    strict = sum(1 for j, h in pairs if j < h)       # human gave credit the judge did not
    out = {"graded": len(pairs), "exact_agreement": round(exact / len(pairs), 3),
           "covered_vs_not_agreement": round(binary / len(pairs), 3),
           "judge_more_lenient": lenient, "judge_stricter": strict,
           "judge_mean": round(sum(j for j, _ in pairs) / len(pairs), 3),
           "human_mean": round(sum(h for _, h in pairs) / len(pairs), 3)}
    print(json.dumps(out, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser(prog="python -m eval.handcheck")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("answers")
    s.add_argument("--n", type=int, default=40)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--out", default="reports/handcheck.csv")
    c = sub.add_parser("score")
    c.add_argument("csv")
    a = ap.parse_args()
    if a.cmd == "sample":
        sample(Path(a.answers), a.n, a.seed, ROOT / a.out)
    else:
        score(Path(a.csv))


if __name__ == "__main__":
    main()
