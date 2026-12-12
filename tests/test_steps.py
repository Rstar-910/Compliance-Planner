"""Step-wise evaluation: snapshots, replaying draft + verify on frozen inputs, the retrieval and understand steps."""
import json

import pytest

from app.llm.budget import RequestBudget
from eval import steps
from tests.fake_llm import FakeLLM
from tests.paths import DOCS_DIR, HAS_INDEX, INDEX_DIR
from tests.test_pipeline_api import SCENARIO, models_yaml, runtime  # noqa: F401  (fixture)

pytestmark = pytest.mark.skipif(not HAS_INDEX, reason="index not built (run `ingest`)")


@pytest.fixture(scope="module")
def index():
    from app.ingest.index import Index
    return Index(INDEX_DIR, DOCS_DIR)


def test_retrieved_excerpts_can_be_rebuilt_from_their_ids(index):
    from app.retrieve import Retriever
    r = Retriever(index, max_chunks=10)
    got = r.search(["static IP API key client"])
    again = r.from_ids([x.chunk.chunk_id for x in got])
    assert [(x.chunk.chunk_id, x.status, x.replaced_by) for x in again] == \
           [(x.chunk.chunk_id, x.status, x.replaced_by) for x in got]
    with pytest.raises(KeyError):
        r.from_ids(["no-such-chunk"])


async def test_replay_runs_only_draft_and_verify_on_the_frozen_excerpts(index, models_yaml, tmp_path):  # noqa: F811
    fake = FakeLLM()
    rt = runtime(index, models_yaml, tmp_path, fake)
    first = await rt.planner.plan(SCENARIO, RequestBudget(cap_usd=1.0), trace=True)
    frozen = {"analysis": first["_trace"]["analysis"], "chunk_ids": [x["chunk_id"] for x in first["_trace"]["retrieved"]]}
    fake.calls.clear()
    again = await rt.planner.plan(SCENARIO, RequestBudget(cap_usd=1.0), trace=True, frozen=frozen)
    assert [step for _, step in fake.calls] == ["draft", "verify"]                 # no understand call
    assert [x["chunk_id"] for x in again["_trace"]["retrieved"]] == frozen["chunk_ids"]
    assert again["plan"] == first["plan"]                                          # same inputs, same answer


def test_snapshot_round_trip_and_index_check(tmp_path):
    answers = tmp_path / "a.answers.jsonl"
    answers.write_text("\n".join(json.dumps(r) for r in [
        {"id": "S01", "ok": True, "trace": {"analysis": {"queries": ["q"]}, "retrieved": [{"chunk_id": "01#p2#0"}]}},
        {"id": "S02", "ok": False, "error": "x"}]))
    out = tmp_path / "snap.jsonl"
    assert steps.make_snapshot(answers, out, INDEX_DIR) == 1                       # failed answers are skipped
    meta, rows = steps.load_snapshot(out, INDEX_DIR)
    assert rows == {"S01": {"analysis": {"queries": ["q"]}, "chunk_ids": ["01#p2#0"]}} and meta["from"] == answers.name
    assert steps.frozen_inputs(rows, [{"id": "S01"}]) == rows
    with pytest.raises(ValueError):
        steps.frozen_inputs(rows, [{"id": "S01"}, {"id": "S02"}])                  # a replay never mixes modes
    other = tmp_path / "idx"
    other.mkdir()
    (other / "chunks.jsonl").write_text("{}\n")
    with pytest.raises(ValueError):
        steps.load_snapshot(out, other)                                            # chunk ids of another index


def test_retrieve_step_counts_pages_and_requirement_text(index):
    import re

    from app.retrieve import Retriever
    scen = {"id": "T", "scenario": "What does a broker need for client static IP and API keys?", "must_include": [
        {"point": "p", "section": "plan", "citations": [{"document": "03_NSE_2025-05-05_Implementation-Standards.pdf",
                                                         "page": 2}]}]}
    rep = steps.retrieve_metrics(Retriever(index, max_chunks=28), [scen], {"T": {"queries": ["static IP API key"]}},
                                 {("T", 1): re.compile("static IP", re.I)})
    assert rep["gold_page_recall"] == 1.0 and rep["requirement_shown_recall"] == 1.0
    none = steps.retrieve_metrics(Retriever(index, max_chunks=28), [scen], {}, {("T", 1): re.compile("zzz-no-such")})
    assert none["requirement_shown_recall"] == 0.0 and none["per_scenario"][0]["evidence_missed"] == 1


def test_understand_report_measures_recall_spread_and_repeatability(index):
    from app.retrieve import Retriever
    scen = [{"id": "T", "scenario": "x", "must_include": [
        {"point": "p", "section": "plan", "citations": [{"document": "03_NSE_2025-05-05_Implementation-Standards.pdf",
                                                         "page": 2}]}]}]
    good, bad = {"queries": ["static IP mapped to API keys client"]}, {"queries": ["weather in Mumbai"]}
    rep = steps.understand_report(Retriever(index, max_chunks=5), scen, {"T": [good, bad, None]})
    assert rep["runs_per_scenario"] == 3 and rep["scenarios_with_identical_queries"] == 0
    assert rep["mean_spread_between_samples"] > 0                                  # the two samples disagree
    assert rep["failed_calls"] == 1 and rep["scenarios"] == 1                      # a failed call is not a sample
    one = steps.understand_report(Retriever(index, max_chunks=5), scen, {"T": [good, None]})
    assert one["scenarios"] == 0                                                   # one sample has no spread


def test_every_evidence_label_matches_its_gold_page():
    pages = {(r["document"], r["page"]): r["text"] for r in map(json.loads, open(INDEX_DIR / "pages.jsonl"))}
    scen = {s["id"]: s for s in map(json.loads, open(steps.ROOT / "eval/scenarios.jsonl"))}
    for (sid, n), rx in steps.load_evidence().items():
        gold = scen[sid]["must_include"][n - 1]["citations"]
        assert any(rx.search(pages.get((c["document"], c["page"]), "")) for c in gold), (sid, n)


def test_verify_claim_set_is_well_formed():
    """Labels and verdicts use the fixed vocabulary, and every quote is on its cited page (as the verifier saw it)."""
    pages = {(r["document"], r["page"]): " ".join(r["text"].split()) for r in map(json.loads, open(INDEX_DIR / "pages.jsonl"))}
    claims = steps.load_claims()
    assert len({c["id"] for c in claims}) == len(claims) >= 40
    for c in claims:
        assert c["label"] in ("supported", "unsupported") and c["kind"] in ("plan", "not_allowed"), c["id"]
        assert c["verifier_in_run"] in ("accepted", "rejected"), c["id"]
        for cit in c["item"]["citations"]:
            assert " ".join(cit["quote"].split()) in pages[(cit["document"], cit["page"])], c["id"]


async def test_verify_step_is_scored_against_the_labels(index, models_yaml, tmp_path):  # noqa: F811
    cit = [{"document": "03_NSE_2025-05-05_Implementation-Standards.pdf", "page": 2, "quote": "static IP"}]

    def claim(i, kind, label, run="r", scen="S1"):
        key = "step" if kind == "plan" else "what"
        return {"id": i, "scenario": scen, "kind": kind, "item": {key: i, "why": "w", "citations": cit},
                "label": label, "source_run": run, "verifier_in_run": "accepted"}
    claims = [claim("A", "plan", "supported"), claim("B", "plan", "unsupported"),
              claim("C", "not_allowed", "unsupported"), claim("D", "plan", "supported", scen="S2")]
    assert [[c["id"] for c in b] for b in steps.claim_batches(claims)] == [["A", "B", "C"], ["D"]]
    fake = FakeLLM(verify_rejects={"P2"})          # in each batch: rejects the 2nd plan item (B), keeps the rest
    rt = runtime(index, models_yaml, tmp_path, fake)
    got = await steps.verify_samples(rt.planner, claims, ["big"], runs=2, budget_usd=1.0)
    assert got == {"A": [True, True], "B": [False, False], "C": [True, True], "D": [True, True]}
    assert [step for _, step in fake.calls] == ["verify"] * 4                      # 2 batches x 2 runs, verify only
    rep = steps.verify_report(claims, got)
    assert rep["false_rejection_rate"] == 0.0 and rep["false_acceptance_rate"] == 0.5    # C kept, B rejected
    assert rep["failed_calls"] == 0 and rep["claims_with_changing_verdict"] == 0
    assert [w["id"] for w in rep["wrong"]] == ["C"]
    assert rep["in_the_original_runs"]["false_acceptance_rate"] == 1.0


async def test_verify_step_retries_batches_whose_call_failed():
    from app.pipeline.planner import PipelineError

    class Flaky:                                    # the first verify call fails, as under a provider's 429s
        calls = 0

        async def _llm_verify(self, plan, na, chain, budget, models_used, stats):
            Flaky.calls += 1
            if Flaky.calls == 1:
                raise PipelineError("429")
            return plan, na, []
    cit = [{"document": "d", "page": 1, "quote": "q"}]
    claims = [{"id": i, "scenario": s, "kind": "plan", "item": {"step": i, "citations": cit}, "label": "supported",
               "source_run": "r", "verifier_in_run": "accepted"} for i, s in (("A", "S1"), ("B", "S2"))]
    got = await steps.verify_samples(Flaky(), claims, ["m"], runs=1, budget_usd=1.0, pause_s=0)
    assert got == {"A": [True], "B": [True]} and Flaky.calls == 3                 # 2 batches + 1 retry
    Flaky.calls = -100                                                             # never fails again
    none = await steps.verify_samples(Flaky(), claims, ["m"], runs=2, budget_usd=1.0, retry_rounds=0, pause_s=0)
    assert none == {"A": [True, True], "B": [True, True]}
