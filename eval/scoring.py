"""Scoring one answer against one eval scenario.

Metrics (per scenario; aggregated as means):
  accuracy          key-point recall judged by an LLM: a gold point counts 1 if the answer states all of
                    it in the right section (plan / not_allowed / open_question), 0.5 if it states only
                    part of it, half again if in the wrong section, else 0.
  citation_recall   deterministic: share of gold points (that have gold citations) for which the answer
                    cites one of the acceptable documents at the gold page (+/-1 page).
  hallucination     share of answer claims (plan + not_allowed items) that are unsupported:
                    no citation, OR a quote that is not on the cited page (deterministic check against
                    the source text), OR quotes the judge says do not support the claim.
  violations        must_not_include statements the answer asserts (judged). Each one subtracts a key
                    point from accuracy: accuracy = max(0, (points covered - violations) / points).
  stale             claims whose only support is a citation the scenario marks as superseded.
  hedged            plan / not_allowed key points the answer covered only as an open question (the documents
                    state them, the answer did not commit) - a failure mode seen in tuning runs.
  section scores    the same per-point score, separately for plan, not_allowed and open_question points
                    (e.g. are prohibitions caught as prohibitions?).
  quality           0.6*accuracy + 0.2*citation_recall + 0.2*(1 - hallucination)   (the optimizer's bar)
"""
from __future__ import annotations

import json

from app.pipeline.verify import find_quote

JUDGE_SYSTEM = """You grade answers of a regulatory compliance planner against an answer key.
You get (1) KEY POINTS a correct answer must contain, each with the section it belongs in
(plan = a requirement/step/allowed action, not_allowed = something forbidden, open_question = the documents
do not settle it), and (2) the ANSWER's items (ids A1, A2, ...), each with its section and the quotes it cites.

For each key point:
  "evidence": the id of the answer item that states this point (same requirement, fact or number; wording
              may differ; an item may cover several points; text inside a not_allowed item's "alternative"
              counts), or null if no item states it.
  "complete": true if that item states ALL of the point - every number, condition, party and exception in
              it; false if it states only part (e.g. the point names two requirements and the item gives one,
              or the item omits the number). Use null when evidence is null.
  "section_ok": true if that item presents the point with the same polarity (required/allowed vs forbidden vs
              unsettled). A requirement stated inside a not_allowed item's alternative counts as plan.
For each answer item that is a plan or not_allowed item:
  "supported": do its quotes, read literally, support what the item claims? Partial/related is NOT support.
For each FORBIDDEN statement (false claims a correct answer must not make):
  "evidence": the id of the answer item that asserts the statement as true (same claim, any wording), or
              null. Mentioning it in order to reject it, or as an open question, is NOT asserting it.

Return ONLY JSON:
{"points": [{"n": 1, "evidence": "A3", "complete": true, "section_ok": true}],
 "items": [{"id": "A1", "supported": true}],
 "forbidden": [{"n": 1, "evidence": null}]}"""


def answer_items(answer: dict) -> list[dict]:
    items = []
    for it in answer.get("plan", []):
        items.append({"section": "plan", "text": f"{it.get('step', '')} - {it.get('why', '')}",
                      "citations": it.get("citations", [])})
    for it in answer.get("not_allowed", []):
        items.append({"section": "not_allowed",
                      "text": f"NOT ALLOWED: {it.get('what', '')} - alternative: {it.get('alternative', '')}",
                      "citations": it.get("citations", [])})
    for it in answer.get("open_questions", []):
        items.append({"section": "open_question", "text": f"{it.get('question', '')} - {it.get('why_unclear', '')}",
                      "citations": []})
    for n, it in enumerate(items, 1):
        it["id"] = f"A{n}"
    return items


def judge_user(scenario: dict, items: list[dict]) -> str:
    points = [{"n": n, "section": p["section"], "point": p["point"]} for n, p in enumerate(scenario["must_include"], 1)]
    shown = [{"id": i["id"], "section": i["section"], "text": i["text"][:500],
              "quotes": [c.get("quote", "")[:300] for c in i["citations"]]} for i in items]
    forbidden = [{"n": n, "statement": s} for n, s in enumerate(scenario.get("must_not_include") or [], 1)]
    return (f"SCENARIO: {scenario['scenario']}\n\nKEY POINTS:\n{json.dumps(points, ensure_ascii=False, indent=1)}"
            f"\n\nFORBIDDEN STATEMENTS:\n{json.dumps(forbidden, ensure_ascii=False, indent=1)}"
            f"\n\nANSWER ITEMS:\n{json.dumps(shown, ensure_ascii=False, indent=1)}")


def _cites(c: dict, gold: dict) -> bool:
    return c.get("document") == gold["document"] and abs(int(c.get("page", -99)) - int(gold["page"])) <= 1


def deterministic_checks(scenario: dict, answer: dict, pages: dict) -> dict:
    items = answer_items(answer)
    claims = [i for i in items if i["section"] != "open_question"]
    all_cits = [c for i in claims for c in i["citations"]]
    # citation recall
    gold_points = [p for p in scenario["must_include"] if p["citations"]]
    hit = sum(any(_cites(c, g) for c in all_cits for g in p["citations"]) for p in gold_points)
    citation_recall = hit / len(gold_points) if gold_points else 1.0
    # quote grounding per claim
    ungrounded = set()
    for i in claims:
        if not i["citations"]:
            ungrounded.add(i["id"])
            continue
        for c in i["citations"]:
            text = pages.get((c.get("document"), c.get("page")), "")
            if not text or not find_quote(c.get("quote", ""), text):
                ungrounded.add(i["id"])
                break
    stale = [g for g in scenario.get("stale", [])]
    stale_claims = sum(1 for i in claims
                       if i["citations"] and all(any(_cites(c, s) for s in stale) for c in i["citations"]))
    return {"items": items, "claims": claims, "citation_recall": citation_recall,
            "ungrounded": ungrounded, "stale_claims": stale_claims}


def combine(scenario: dict, det: dict, judge: dict | None) -> dict:
    n_points = len(scenario["must_include"])
    ids = {i["id"] for i in det["items"]}
    points = point_scores(scenario, det["items"], judge)
    score = sum(p["score"] for p in points)
    # A forbidden statement counts only if the judge names a real answer item that asserts it.
    n_forbidden = len(scenario.get("must_not_include") or [])
    violated = {int(f.get("n", 0)) for f in (judge or {}).get("forbidden", [])
                if isinstance(f, dict) and f.get("evidence") and str(f["evidence"]) in ids
                and 1 <= int(f.get("n", 0)) <= n_forbidden}
    accuracy = max(0.0, (score - len(violated)) / n_points) if n_points else 1.0
    unsupported = {str(i.get("id")) for i in (judge or {}).get("items", [])
                   if isinstance(i, dict) and i.get("supported") is False}
    claim_ids = {c["id"] for c in det["claims"]}
    bad = det["ungrounded"] | (unsupported & claim_ids)
    n_claims = len(claim_ids)
    halluc = len(bad) / n_claims if n_claims else 0.0
    quality = 0.6 * accuracy + 0.2 * det["citation_recall"] + 0.2 * (1 - halluc)
    sec = section_summary(points) if judge is not None else None
    return {"judged": judge is not None, "accuracy": round(accuracy, 4),
            "hedged_points": sec["hedged"] if sec else 0, "plan_na_points": sec["plan_na_points"] if sec else 0,
            "sections": {k: sec[k] for k in SECTIONS} if sec else {},
            "citation_recall": round(det["citation_recall"], 4),
            "hallucination_rate": round(halluc, 4), "claims": n_claims, "bad_claims": len(bad),
            "stale_claims": det["stale_claims"], "violations": len(violated), "quality": round(quality, 4)}


SECTIONS = ("plan", "not_allowed", "open_question")


def point_scores(scenario: dict, items: list[dict], judge: dict | None) -> list[dict]:
    """Per key point: its section, the score it earned (1 / 0.5 / 0.25 / 0) and the section of the answer item
    the judge named as evidence (None when not covered)."""
    pts = {int(p.get("n", 0)): p for p in (judge or {}).get("points", []) if isinstance(p, dict)}
    section_of = {i["id"]: i["section"] for i in items}
    out = []
    for n, point in enumerate(scenario["must_include"], 1):
        p = pts.get(n, {})
        ev = str(p.get("evidence")) if p.get("evidence") else None
        covered = (ev in section_of) if ev else bool(p.get("covered"))   # evidence must name a real item
        value = 0.0
        if covered:
            value = 1.0 if p.get("complete", True) is not False else 0.5   # partly stated
            value = value if p.get("section_ok", True) else value / 2      # wrong section
        out.append({"section": point["section"], "score": value, "evidence_section": section_of.get(ev)})
    return out


def section_summary(points: list[dict]) -> dict:
    """{"hedged": n, "plan_na_points": n, "<section>": [n_points, score_sum]} for one or more scenarios."""
    out = {"hedged": 0, "plan_na_points": 0, **{sec: [0, 0.0] for sec in SECTIONS}}
    for p in points:
        out[p["section"]][0] += 1
        out[p["section"]][1] += p["score"]
        if p["section"] != "open_question":
            out["plan_na_points"] += 1
            out["hedged"] += p["evidence_section"] == "open_question"
    return out


def raw_draft_grounding(trace: dict, pages: dict) -> tuple[int, int]:
    """(claims, ungrounded) in the model's draft BEFORE verification - shows what the verifier removes."""
    raw, labels = trace.get("raw_draft", {}), trace.get("labels", {})
    total = bad = 0
    for it in (raw.get("plan") or []) + (raw.get("not_allowed") or []):
        if not isinstance(it, dict):
            continue
        total += 1
        ok = False
        for c in it.get("citations") or []:
            lab = labels.get(str(c.get("chunk", "")).strip("[] "))
            page = pages.get((lab.get("document", lab.get("doc")), lab["page"]), "") if lab else ""
            if lab and find_quote(str(c.get("quote", "")), page):
                ok = True
        bad += 0 if ok else 1
    return total, bad
