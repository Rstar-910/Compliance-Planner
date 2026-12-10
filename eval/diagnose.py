"""Explain WHY key points were missed, from an `evaluate` run's answers file.

    python -m eval.diagnose reports/eval.answers.jsonl

For every gold key point the judge did not mark as covered (in the right section), assign the
first stage of the pipeline where it was lost:

  retrieval_miss   none of the point's gold pages was among the retrieved excerpts
  generation_miss  a gold page was retrieved, but the draft did not cite it for anything
  verifier_drop    the raw draft cited a gold page, but the final answer no longer does
                   (the quote failed the source check or the LLM verifier rejected the claim)
  judge_or_key     the final answer cites a gold page, yet the judge says the point is not covered
                   -> either the claim is incomplete/wrong, or the judge / answer key is too strict
  unsettled_missed an open-question point (no gold citation) that the answer did not flag
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

from eval import scoring

ROOT = Path(__file__).resolve().parent.parent


def is_covered(v: dict, ids: set[str]) -> bool:
    """Same rule as eval/scoring.combine: the judge must name a real answer item as evidence
    (older verdicts used a plain "covered" flag)."""
    ev = v.get("evidence")
    return (str(ev) in ids) if ev else bool(v.get("covered"))


def pages_of(cits) -> set[tuple[str, int]]:
    return {(c["document"], int(c["page"])) for c in cits}


def near(gold: set, have: set, tol: int = 1) -> bool:
    return any(d == gd and abs(p - gp) <= tol for gd, gp in gold for d, p in have)


def main(path: str):
    scen = {json.loads(line)["id"]: json.loads(line) for line in open(ROOT / "eval/scenarios.jsonl")}
    rows = [json.loads(line) for line in open(path)]
    cats = collections.Counter()
    by_tag = collections.defaultdict(collections.Counter)
    examples = collections.defaultdict(list)
    n_points = covered = retrieved_any = with_cites = 0
    for r in rows:
        s = scen[r["id"]]
        if not r["ok"]:
            cats["answer_failed"] += len(s["must_include"])
            continue
        tr, ans, jd = r.get("trace", {}), r["answer"], r.get("judge", {})
        retrieved = {(x.get("document", x.get("doc")), x["page"]) for x in tr.get("retrieved", [])}
        labels = tr.get("labels", {})
        raw_cited = set()
        raw = tr.get("raw_draft", {})
        for it in (raw.get("plan") or []) + (raw.get("not_allowed") or []):
            for c in (it.get("citations") or []) if isinstance(it, dict) else []:
                lab = labels.get(str(c.get("chunk", "")).strip("[] "))
                if lab:
                    raw_cited.add((lab.get("document", lab.get("doc")), lab["page"]))
        final_cited = set()
        for it in ans["plan"] + ans["not_allowed"]:
            final_cited |= pages_of(it["citations"])
        verdict = {int(p.get("n", 0)): p for p in jd.get("points", []) if isinstance(p, dict)}
        ids = {i["id"] for i in scoring.answer_items(ans)}
        for n, pt in enumerate(s["must_include"], 1):
            n_points += 1
            gold = pages_of(pt["citations"])
            if gold:
                with_cites += 1
                retrieved_any += near(gold, retrieved, 0)
            v = verdict.get(n, {})
            hit = is_covered(v, ids)
            if hit and v.get("section_ok", True):
                covered += 1
                continue
            if not gold:
                cat = "unsettled_missed"
            elif not near(gold, retrieved, 0):
                cat = "retrieval_miss"
            elif near(gold, final_cited):
                cat = "judge_or_key"
            elif near(gold, raw_cited):
                cat = "verifier_drop"
            else:
                cat = "generation_miss"
            if hit and not v.get("section_ok", True):
                cat = "wrong_section"
            cats[cat] += 1
            for t in s["category"]:
                by_tag[t][cat] += 1
            examples[cat].append(f"{r['id']} #{n}: {pt['point'][:110]}")

    print(f"answers: {len(rows)}  key points: {n_points}  covered: {covered} ({covered / max(1, n_points):.0%})")
    print(f"retrieval recall (gold page among excerpts): {retrieved_any}/{with_cites} = "
          f"{retrieved_any / max(1, with_cites):.0%}")
    print("\nmissed points by first stage where they were lost:")
    for c, k in cats.most_common():
        print(f"  {c:18} {k}")
    print("\nby scenario tag:")
    for t, c in sorted(by_tag.items()):
        print(f"  {t:12} {dict(c)}")
    for c in ("retrieval_miss", "generation_miss", "verifier_drop", "judge_or_key", "unsettled_missed",
              "wrong_section"):
        if examples[c]:
            print(f"\n[{c}] examples:")
            for e in examples[c][:8]:
                print("  ", e)
    ver = collections.Counter()
    for r in rows:
        if r["ok"]:
            for k, v in r["answer"]["usage"].get("verification", {}).items():
                if isinstance(v, int):
                    ver[k] += v
    print("\nverifier totals:", dict(ver))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "reports/eval.answers.jsonl"))
