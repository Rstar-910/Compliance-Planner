"""Eval scoring on hand-made answers (no models)."""
from eval import scoring

SCEN = {"id": "T1", "scenario": "x", "must_include": [
    {"point": "p1", "section": "plan", "citations": [{"document": "d.pdf", "page": 3}]},
    {"point": "p2", "section": "not_allowed", "citations": []}],
    "must_not_include": ["Market orders are permitted for algo orders"], "stale": []}
ANSWER = {"plan": [{"step": "s", "why": "w", "citations": [{"document": "d.pdf", "page": 4, "quote": "rule text here ok"}]}],
          "not_allowed": [{"what": "market orders", "alternative": "limit", "citations": []}], "open_questions": []}
PAGES = {("d.pdf", 4): "the rule text here ok and more"}


def score(judge):
    return scoring.combine(SCEN, scoring.deterministic_checks(SCEN, ANSWER, PAGES), judge)


def test_points_sections_citations_and_hallucination():
    s = score({"points": [{"n": 1, "evidence": "A1", "section_ok": True}, {"n": 2, "evidence": "A2", "section_ok": False}],
               "items": [{"id": "A1", "supported": True}, {"id": "A2", "supported": True}], "forbidden": []})
    assert s["accuracy"] == 0.75                 # 1 + 0.5 (right content, wrong section) over 2 points
    assert s["citation_recall"] == 1.0           # page 4 is within +-1 of gold page 3
    assert s["hallucination_rate"] == 0.5        # A2 has no citation
    assert s["violations"] == 0


def test_forbidden_statement_costs_a_key_point_only_with_real_evidence():
    base = {"points": [{"n": 1, "evidence": "A1", "section_ok": True}, {"n": 2, "evidence": "A2", "section_ok": True}],
            "items": []}
    assert score({**base, "forbidden": [{"n": 1, "evidence": "A1"}]})["accuracy"] == 0.5
    assert score({**base, "forbidden": [{"n": 1, "evidence": "A1"}]})["violations"] == 1
    assert score({**base, "forbidden": [{"n": 1, "evidence": None}]})["accuracy"] == 1.0   # not asserted
    assert score({**base, "forbidden": [{"n": 1, "evidence": "A9"}]})["accuracy"] == 1.0   # no such item
    assert score({**base, "forbidden": [{"n": 7, "evidence": "A1"}]})["accuracy"] == 1.0   # no such statement
    worst = {"points": [], "items": [], "forbidden": [{"n": 1, "evidence": "A2"}]}
    assert score(worst)["accuracy"] == 0.0                                                # floored at 0


def test_judge_prompt_lists_forbidden_statements():
    user = scoring.judge_user(SCEN, scoring.answer_items(ANSWER))
    assert "FORBIDDEN STATEMENTS" in user and "Market orders are permitted" in user


def test_handcheck_sample_and_agreement(tmp_path):
    import csv
    import json

    from eval import handcheck
    ans = tmp_path / "a.jsonl"
    judge = {"points": [{"n": 1, "evidence": "A1", "section_ok": True}, {"n": 2, "evidence": None}], "items": []}
    ans.write_text(json.dumps({"id": "S16", "ok": True, "answer": ANSWER, "judge": judge}) + "\n")
    out = tmp_path / "h.csv"
    handcheck.sample(ans, 10, 1, out)
    rows = list(csv.DictReader(open(out)))
    assert rows and rows[0]["judge_item"] and rows[0]["answer"]
    rows[0]["human_covered"] = "0"            # human disagrees: the judge gave credit
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=handcheck.COLS)
        w.writeheader()
        w.writerows(rows)
    r = handcheck.score(out)
    assert r["graded"] == 1 and r["judge_more_lenient"] == 1 and r["exact_agreement"] == 0.0


def test_partly_stated_points_earn_half():
    base = {"items": [], "forbidden": []}
    full = score({**base, "points": [{"n": 1, "evidence": "A1", "complete": True}, {"n": 2, "evidence": "A2"}]})
    part = score({**base, "points": [{"n": 1, "evidence": "A1", "complete": False}, {"n": 2, "evidence": "A2"}]})
    both = score({**base, "points": [{"n": 1, "evidence": "A1", "complete": False, "section_ok": False},
                                     {"n": 2, "evidence": None}]})
    assert full["accuracy"] == 1.0 and part["accuracy"] == 0.75 and both["accuracy"] == 0.125
