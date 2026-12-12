"""Eval reporting: hedging and per-section scores, confidence intervals, run comparison (no models)."""
import csv
import json

import pytest

from eval import scoring
from eval.compare import compare
from eval.runner import ScenarioResult, summarize
from eval.stats import bootstrap_mean_ci, paired_diff_ci

SCEN = {"id": "T1", "scenario": "x", "category": ["plan"], "split": "dev", "must_include": [
    {"point": "p1", "section": "plan", "citations": []},
    {"point": "p2", "section": "not_allowed", "citations": []},
    {"point": "p3", "section": "open_question", "citations": []}], "must_not_include": [], "stale": []}
ANSWER = {"plan": [{"step": "s", "why": "w", "citations": []}],
          "not_allowed": [],
          "open_questions": [{"question": "is p2 allowed?", "why_unclear": "?"},
                             {"question": "p3?", "why_unclear": "?"}]}
# A1 = plan item, A2 / A3 = open questions. The answer asks about p2 instead of saying it is forbidden.
HEDGED = {"points": [{"n": 1, "evidence": "A1"}, {"n": 2, "evidence": "A2", "section_ok": False},
                     {"n": 3, "evidence": "A3"}], "items": [], "forbidden": []}


def test_a_point_answered_only_as_an_open_question_counts_as_hedged():
    s = scoring.combine(SCEN, scoring.deterministic_checks(SCEN, ANSWER, {}), HEDGED)
    assert s["hedged_points"] == 1 and s["plan_na_points"] == 2
    assert s["sections"] == {"plan": [1, 1.0], "not_allowed": [1, 0.5], "open_question": [1, 1.0]}
    assert s["accuracy"] == pytest.approx(2.5 / 3, abs=1e-4)   # section scores add up to the accuracy


def test_unjudged_answers_have_no_section_scores():
    s = scoring.combine(SCEN, scoring.deterministic_checks(SCEN, ANSWER, {}), None)
    assert s["hedged_points"] == 0 and s["sections"] == {}


def test_summary_reports_hedging_rate_and_section_accuracy():
    def res(i, hedged, sections, judged=True):
        return ScenarioResult(i, True, judged=judged, hedged_points=hedged, plan_na_points=2, sections=sections)
    out = summarize([res("a", 1, {"plan": [1, 1.0], "not_allowed": [1, 0.5]}),
                     res("b", 0, {"plan": [2, 1.0]}),
                     res("c", 2, {"plan": [2, 0.0]}, judged=False)])      # unjudged: left out
    assert out.hedging_rate == 0.25                                        # 1 of 4 judged plan/na points
    assert out.section_accuracy == {"plan": round(2 / 3, 4), "not_allowed": 0.5}


def test_bootstrap_interval_contains_the_mean_and_is_reproducible():
    xs = [0.2, 0.5, 0.6, 0.8, 0.9, 1.0, 0.4, 0.7]
    m, lo, hi = bootstrap_mean_ci(xs)
    assert lo < m < hi and m == pytest.approx(sum(xs) / len(xs))
    assert bootstrap_mean_ci(xs) == (m, lo, hi)                           # fixed seed
    assert bootstrap_mean_ci([0.5] * 10) == (0.5, 0.5, 0.5)
    assert bootstrap_mean_ci([]) == (0.0, 0.0, 0.0)


def test_paired_difference_sees_a_consistent_small_gain_that_unpaired_means_hide():
    before = [0.2, 0.9, 0.4, 1.0, 0.6, 0.3, 0.8, 0.5]
    after = [x + 0.05 for x in before]
    d, lo, hi = paired_diff_ci(before, after)
    assert d == pytest.approx(0.05) and lo > 0                            # every scenario improved
    _, blo, bhi = bootstrap_mean_ci(before)
    assert bhi - blo > 0.2                                                # yet the two runs' intervals overlap
    with pytest.raises(ValueError):
        paired_diff_ci([1.0], [1.0, 2.0])


def _write_run(tmp_path, name, rows, judge_model="j1"):
    cols = ["id", "ok", "judged", "quality", "accuracy", "citation_recall", "hallucination_rate", "cost_usd",
            "latency_ms", "judge_model"]
    path = tmp_path / f"{name}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i, q, ok in rows:
            w.writerow({"id": i, "ok": ok, "judged": "True", "quality": q, "accuracy": q, "citation_recall": 1,
                        "hallucination_rate": 0, "cost_usd": 0.01, "latency_ms": 1000, "judge_model": judge_model})
    with open(path.with_suffix(".answers.jsonl"), "w") as f:
        for i, _, ok in rows:
            f.write(json.dumps({"id": i, "ok": ok == "True", "answer": ANSWER, "judge": HEDGED}) + "\n")
    return path


def test_compare_pairs_scenarios_and_lists_regressions(tmp_path):
    scen = tmp_path / "s.jsonl"
    scen.write_text("\n".join(json.dumps({**SCEN, "id": i}) for i in ("S1", "S2", "S3")))
    a = _write_run(tmp_path, "a", [("S1", 0.5, "True"), ("S2", 0.9, "True"), ("S3", 0.4, "True")])
    b = _write_run(tmp_path, "b", [("S1", 0.7, "True"), ("S2", 0.6, "True"), ("S3", 0.4, "False")])
    out = compare(a, b, scen)
    assert "paired over 2 scenarios" in out and "S3" in out.splitlines()[2]   # failed in one run: left out
    assert "S2     0.900 -> 0.600" in out and "S1     0.500 -> 0.700" in out
    assert "hedged (of plan+na)" in out and "WARNING" not in out
    c = _write_run(tmp_path, "c", [("S1", 0.7, "True"), ("S2", 0.6, "True")], judge_model="j2")
    assert "graded by different judges (j1 -> j2)" in compare(a, c, scen)


def test_summary_reports_intervals_around_the_headline_numbers():
    rs = [ScenarioResult(f"s{i}", True, judged=True, quality=q, accuracy=q, citation_recall=1.0, claims=4,
                         bad_claims=b) for i, (q, b) in enumerate([(0.5, 0), (0.7, 1), (0.9, 0), (1.0, 2), (0.6, 0)])]
    rs.append(ScenarioResult("failed", False))                            # a failed answer counts 0
    s = summarize(rs)
    for metric in ("quality", "accuracy", "citation_recall", "hallucination_rate"):
        lo, hi = s.ci95[metric]
        assert lo <= getattr(s, metric) <= hi, metric
    assert s.quality == pytest.approx(3.7 / 6) and s.ci95["quality"][0] < s.quality < s.ci95["quality"][1]
    assert s.hallucination_rate == 3 / 20                                 # pooled over claims, like its interval


def test_calibration_compares_judge_and_human_per_grader():
    from eval.calibrate import pairs, report
    scen = {"T1": SCEN}
    cal = [{"id": "T1", "answer": ANSWER, "points": [
        {"n": 1, "point": "p1", "grades": {"claude": 1.0, "user": 0.5}},
        {"n": 2, "point": "p2", "grades": {"claude": 0.5}},
        {"n": 3, "point": "p3 (key since reworded)", "grades": {"claude": 1.0}}]}]   # skipped: key changed
    got = pairs(cal, {"T1": HEDGED}, scen)
    assert got == {"claude": [(1.0, 1.0), (0.5, 0.5)], "user": [(1.0, 0.5)]}
    rep = report(got)
    assert rep["claude"]["exact_agreement"] == 1.0 and rep["claude"]["bias"] == 0.0
    assert rep["user"]["bias"] == 0.5 and rep["user"]["judge_more_lenient"] == 1


def test_shipped_calibration_set_still_matches_the_eval_key():
    from eval.calibrate import _scenarios, load, pairs
    cal = load()
    got = pairs(cal, {r["id"]: r["judge"] for r in cal}, _scenarios())
    assert len(got["claude"]) == sum(len(r["points"]) for r in cal) >= 30   # no point lost to a key edit
    assert len(got["user"]) >= 7


def test_rejudge_grades_only_the_unjudged_answers_and_the_run_round_trips(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from eval import rejudge as rj
    from eval.runner import JudgePanel, load_results, write_run
    scen = {i: {**SCEN, "id": i} for i in ("T1", "T2")}
    det = scoring.deterministic_checks(SCEN, ANSWER, {})
    done = scoring.combine(SCEN, det, HEDGED)
    results = [ScenarioResult("T1", True, judged=True, quality=done["quality"], answer=ANSWER, judge=HEDGED,
                              judge_model="j1"),
               ScenarioResult("T2", True, judged=False, answer=ANSWER)]
    asked = []

    async def fake_judge(rt, model, sc, items, attempts=3):
        asked.append((model, sc["id"]))
        return HEDGED, 0.001
    monkeypatch.setattr(rj, "judge", fake_judge)
    rt = SimpleNamespace(index=SimpleNamespace(pages={}))
    graded = asyncio.run(rj.rejudge(rt, JudgePanel(primary="j1"), results, scen))
    assert graded == ["T2"] and asked == [("j1", "T2")]                  # T1 keeps its stored verdict
    assert results[1].judged and results[1].judge_model == "j1" and results[1].hedged_points == 1
    assert results[1].quality == results[0].quality and results[1].judge_cost_usd == 0.001

    out = tmp_path / "run.csv"
    row = write_run(out, summarize(results), list(scen.values()), {"judge": {"primary": "j1"}})
    assert row["unjudged"] == 0 and row["judge"] == {"primary": "j1"} and "dev" in row["by_split"]
    back = load_results(out)
    assert [(r.id, r.judged, r.quality, r.judge) for r in back] == [(r.id, r.judged, r.quality, r.judge)
                                                                     for r in results]


def test_merge_takes_each_scenarios_first_produced_answer(tmp_path, monkeypatch):
    from eval import merge as m
    from eval.runner import write_run
    scen = [{**SCEN, "id": i} for i in ("T1", "T2")]
    sfile = tmp_path / "s.jsonl"
    sfile.write_text("\n".join(json.dumps(s) for s in scen))
    meta = {"run": {"git_commit": "abc", "config_sha256": {}, "eval_file": str(sfile), "scenarios_sha256": "x"},
            "judge": {"primary": "j1"}, "eval_spend_usd": 0.1}
    ok = scoring.combine(SCEN, scoring.deterministic_checks(SCEN, ANSWER, {}), HEDGED)

    def res(i, produced):
        if not produced:
            return ScenarioResult(i, False, "AllModelsFailed: rate limited")
        return ScenarioResult(i, True, judged=True, quality=ok["quality"], accuracy=ok["accuracy"],
                              answer=ANSWER, judge=HEDGED, judge_model="j1")
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    write_run(a, summarize([res("T1", True), res("T2", False)]), scen, meta)
    write_run(b, summarize([res("T2", True)]), scen[1:], meta)
    m.main([str(tmp_path / "all.csv"), str(a), str(b)])
    merged = json.loads((tmp_path / "all.summary.json").read_text())
    assert merged["ok"] == 2 and merged["unjudged"] == 0 and merged["eval_spend_usd"] == 0.2
    assert merged["merged_from"] == [{"file": "a.csv", "ids": ["T1"]}, {"file": "b.csv", "ids": ["T2"]}]
    assert merged["section_accuracy"]                                   # recomputed from the stored verdicts
    # runs made from different code are not merged unless forced
    write_run(b, summarize([res("T2", True)]), scen[1:], {**meta, "run": {**meta["run"], "git_commit": "def"}})
    with pytest.raises(SystemExit):
        m.main([str(tmp_path / "all.csv"), str(a), str(b)])
    m.main([str(tmp_path / "all.csv"), str(a), str(b), "--force"])
