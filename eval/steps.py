"""Step-wise evaluation: measure one pipeline step with the inputs of the others held fixed.

End-to-end runs are noisy: the understand step writes different search queries every run, and that changes the
excerpts, the draft and the score (the same system scored 0.68-0.89 on the same 6 scenarios). Holding the earlier
steps fixed measures a change where it happens.

    python -m eval.steps snapshot reports/eval_final.answers.jsonl --out eval/snapshots/final.jsonl
        Freeze each scenario's understand output and excerpts from a run (with a fingerprint of the index).
    python -m eval.steps retrieve --snapshot eval/snapshots/final.jsonl [--set neighbors=0] [--split dev]
        Retrieval only, from the frozen queries. No model calls, deterministic: gold-page recall, and
        "requirement shown" recall - is the rule's own text (eval/evidence.json) among the chunks sent?
    python -m eval.steps understand --runs 3 [--split dev] [--ids S01,S02]
        The understand step sampled several times per scenario: gold-page recall of its queries, and how much
        that varies between samples (understand calls only).
    python -m eval.run --replay eval/snapshots/final.jsonl [--split held_out] ...
        Draft + verify on the frozen inputs, graded as usual: two versions of the drafter (or verifier) compared
        on identical excerpts, then paired with `python -m eval.compare`.
    python -m eval.steps verify [--runs 3] [--model gemini-flash]
        The verify step alone, on hand-labelled claims from real runs (eval/verify_claims.jsonl): how often it
        rejects a supported claim and keeps an unsupported one (verify calls only, no judge).

Retrieval is tuned on dev only: held-out scenarios may be measured, never tuned on.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent.parent
EVIDENCE = ROOT / "eval/evidence.json"
CLAIMS = ROOT / "eval/verify_claims.jsonl"


# ---------------------------------------------------------------- snapshots
def index_fingerprint(index_dir: Path) -> str:
    """Identifies the index a snapshot's chunk ids belong to (chunk ids are only stable within one index)."""
    return hashlib.sha256((index_dir / "chunks.jsonl").read_bytes()).hexdigest()[:16]


def make_snapshot(answers: Path, out: Path, index_dir: Path) -> int:
    rows = []
    for line in answers.read_text().splitlines():
        r = json.loads(line)
        t = r.get("trace") or {}
        if r.get("ok") and t.get("retrieved"):
            rows.append({"id": r["id"], "analysis": t.get("analysis") or {},
                         "chunk_ids": [x["chunk_id"] for x in t["retrieved"]]})
    out.parent.mkdir(parents=True, exist_ok=True)
    head = {"_meta": {"from": answers.name, "index_fingerprint": index_fingerprint(index_dir),
                      "created_utc": datetime.now(UTC).isoformat(timespec="seconds"), "scenarios": len(rows)}}
    out.write_text("\n".join(json.dumps(x) for x in [head, *rows]) + "\n")
    return len(rows)


def load_snapshot(path: Path, index_dir: Path | None = None) -> tuple[dict, dict[str, dict]]:
    """(meta, {scenario id: {"analysis", "chunk_ids"}}). With index_dir, refuses a snapshot of another index."""
    lines = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    meta = lines[0].get("_meta", {}) if lines and "_meta" in lines[0] else {}
    rows = {x["id"]: {"analysis": x["analysis"], "chunk_ids": x["chunk_ids"]} for x in lines if "id" in x}
    if index_dir is not None and meta.get("index_fingerprint") != index_fingerprint(index_dir):
        raise ValueError(f"{path.name} was made with a different index (rebuilt since): make a new snapshot")
    return meta, rows


def frozen_inputs(rows: dict[str, dict], scenarios: list[dict]) -> dict[str, dict]:
    """The frozen inputs of these scenarios; every one must be in the snapshot (a replay must not mix modes)."""
    missing = [s["id"] for s in scenarios if s["id"] not in rows]
    if missing:
        raise ValueError(f"not in the snapshot: {', '.join(missing)}")
    return {s["id"]: rows[s["id"]] for s in scenarios}


# ---------------------------------------------------------------- retrieve step
def load_evidence(path: Path = EVIDENCE) -> dict[tuple[str, int], re.Pattern]:
    """eval/evidence.json: {scenario id: {key point number: regex}} - text that states the point's rule."""
    raw = json.loads(path.read_text()) if path.exists() else {}
    return {(sid, int(n)): re.compile(rx, re.I) for sid, pts in raw.items() if not sid.startswith("_")
            for n, rx in pts.items()}


def queries_for(scenario: dict, analysis: dict | None) -> list[str]:
    """The queries the planner searches with: the scenario, then up to 6 queries and 3 issues."""
    a = analysis or {}
    q = [str(x) for x in (a.get("queries") or []) if x][:6] + [str(x) for x in (a.get("issues") or [])][:3]
    return [scenario["scenario"]] + q


def retrieve_metrics(retriever, scenarios: list[dict], analyses: dict[str, dict],
                     evidence: dict[tuple[str, int], re.Pattern]) -> dict:
    """Gold-page recall (exact page), requirement-shown recall (points with evidence) and size of what is sent."""
    page_hit = page_n = shown_hit = shown_n = 0
    words, counts, per = [], [], []
    for s in scenarios:
        got = retriever.search(queries_for(s, analyses.get(s["id"])))
        pages = {(r.chunk.document, r.chunk.page) for r in got}
        words.append(sum(len(r.chunk.text.split()) for r in got))
        counts.append(len(got))
        hits = misses = 0
        for n, p in enumerate(s["must_include"], 1):
            gold = {(c["document"], c["page"]) for c in p["citations"]}
            if gold:
                page_n += 1
                page_hit += bool(gold & pages)
            rx = evidence.get((s["id"], n))
            if rx is not None:
                shown_n += 1
                ok = any(rx.search(r.chunk.text) for r in got if (r.chunk.document, r.chunk.page) in gold)
                shown_hit += ok
                hits, misses = hits + ok, misses + (not ok)
        per.append({"id": s["id"], "excerpts": len(got), "words": words[-1], "evidence_shown": hits,
                    "evidence_missed": misses})
    return {"scenarios": len(scenarios), "gold_page_recall": round(page_hit / max(1, page_n), 4),
            "requirement_shown_recall": round(shown_hit / shown_n, 4) if shown_n else None,
            "points_with_evidence": shown_n, "mean_excerpts": round(fmean(counts), 1) if counts else 0,
            "mean_words": round(fmean(words)) if words else 0, "per_scenario": per}


def _retriever(overrides: list[str]):
    from app.config import load_pipeline, settings
    from app.ingest.index import Index
    from app.retrieve import Retriever
    s = settings()
    cfg = dict(load_pipeline(s.pipeline_path).get("retrieval", {}))
    for o in overrides:
        k, v = o.split("=", 1)
        cfg[k.strip()] = type(cfg.get(k.strip(), 0.0))(v) if k.strip() in cfg else float(v)
    return Retriever(Index(s.index_dir, s.docs_dir), **cfg), cfg, s


# ---------------------------------------------------------------- understand step
async def understand_samples(rt, scenarios: list[dict], runs: int, budget_usd: float,
                             concurrency: int = 1) -> dict[str, list[dict | None]]:
    """`runs` understand outputs per scenario, from the understand step's primary model only (no fallback);
    None where the call failed (left out of the report, and counted)."""
    from app.llm.budget import RequestBudget
    from app.llm.types import AllModelsFailed, BudgetExceeded
    from app.pipeline import prompts
    from app.pipeline.planner import PipelineError
    chain = rt.planner.selection["understand"].chain[:1]
    out: dict[str, list[dict | None]] = {}
    sem = asyncio.Semaphore(concurrency)

    async def one(s):
        async with sem:
            try:
                return await rt.planner._json_step("understand", chain, prompts.UNDERSTAND_SYSTEM,
                                                   prompts.understand_user(s["scenario"]),
                                                   RequestBudget(cap_usd=budget_usd), [])
            except (AllModelsFailed, PipelineError, BudgetExceeded):
                return None
    for s in scenarios:
        out[s["id"]] = list(await asyncio.gather(*[one(s) for _ in range(runs)]))
    return out


def understand_report(retriever, scenarios: list[dict], samples: dict[str, list[dict | None]]) -> dict:
    """Over scenarios with at least two samples: mean gold-page recall of the queries, the spread between a
    scenario's samples, and how many scenarios got the same queries every time."""
    recalls, spreads, identical, used = [], [], 0, 0
    for s in scenarios:
        ok = [a for a in samples[s["id"]] if a is not None]
        if len(ok) < 2:
            continue
        used += 1
        rs = [retrieve_metrics(retriever, [s], {s["id"]: a}, {})["gold_page_recall"] for a in ok]
        recalls.append(fmean(rs))
        spreads.append(max(rs) - min(rs))
        identical += len({json.dumps(a.get("queries")) for a in ok}) == 1
    return {"scenarios": used, "runs_per_scenario": len(next(iter(samples.values()), [])),
            "failed_calls": sum(a is None for v in samples.values() for a in v),
            "mean_gold_page_recall": round(fmean(recalls), 4) if recalls else 0,
            "mean_spread_between_samples": round(fmean(spreads), 4) if spreads else 0,
            "scenarios_with_identical_queries": identical}


# ---------------------------------------------------------------- verify step
def load_claims(path: Path = CLAIMS) -> list[dict]:
    """eval/verify_claims.jsonl: real plan / not_allowed items with their citations, hand-labelled."""
    return [r for r in map(json.loads, filter(str.strip, path.read_text().splitlines())) if "id" in r]


def claim_batches(claims: list[dict]) -> list[list[dict]]:
    """One batch per answer the claims came from (run, scenario): the verifier checks an answer's claims together."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for c in claims:
        groups.setdefault((c["source_run"], c["scenario"]), []).append(c)
    return list(groups.values())


async def verify_samples(planner, claims: list[dict], chain: list[str], runs: int, budget_usd: float,
                         concurrency: int = 1, retry_rounds: int = 2,
                         pause_s: float = 60.0) -> dict[str, list[bool | None]]:
    """{claim id: [accepted? per run]}, from the planner's own verify step; None where the call failed.

    Verify calls are short, so even two at a time can exceed a provider's real request rate. Batches whose call
    failed are tried again after a pause, up to `retry_rounds` times, so a throttled provider thins the sample
    less."""
    from app.llm.budget import RequestBudget
    from app.llm.types import AllModelsFailed, BudgetExceeded
    from app.pipeline.planner import PipelineError
    sem = asyncio.Semaphore(concurrency)

    async def one(batch):
        plan = [c["item"] for c in batch if c["kind"] == "plan"]
        na = [c["item"] for c in batch if c["kind"] != "plan"]
        async with sem:
            try:
                kp, kn, _ = await planner._llm_verify(plan, na, chain, RequestBudget(cap_usd=budget_usd), [],
                                                      {"llm_unsupported": 0})
            except (AllModelsFailed, PipelineError, BudgetExceeded):
                return {c["id"]: None for c in batch}
        kept = {id(x) for x in kp + kn}
        return {c["id"]: id(c["item"]) in kept for c in batch}

    out: dict[str, list[bool | None]] = {c["id"]: [] for c in claims}
    batches = claim_batches(claims)
    for _ in range(runs):
        got: dict[str, bool | None] = {}
        todo = batches
        for round_ in range(retry_rounds + 1):
            if round_:
                await asyncio.sleep(pause_s)
            for res in await asyncio.gather(*[one(b) for b in todo]):
                got.update(res)
            todo = [b for b in todo if got[b[0]["id"]] is None]
            if not todo:
                break
        for k, v in got.items():
            out[k].append(v)
    return out


def verify_report(claims: list[dict], samples: dict[str, list[bool | None]]) -> dict:
    """Error rates of the verifier against the labels, over all verdicts, and how often a claim's verdict flips.

    false_rejection_rate: share of verdicts on supported claims that reject them (a correct item moved to the
    open questions); false_acceptance_rate: share of verdicts on unsupported claims that keep them."""
    def rates(verdicts: dict[str, list[bool | None]]) -> dict:
        sup = [v for c in claims if c["label"] == "supported" for v in verdicts[c["id"]] if v is not None]
        uns = [v for c in claims if c["label"] == "unsupported" for v in verdicts[c["id"]] if v is not None]
        return {"verdicts": len(sup) + len(uns),
                "false_rejection_rate": round(sup.count(False) / len(sup), 4) if sup else None,
                "false_acceptance_rate": round(uns.count(True) / len(uns), 4) if uns else None,
                "agreement": round((sup.count(True) + uns.count(False)) / max(1, len(sup) + len(uns)), 4)}

    in_run = {c["id"]: [c["verifier_in_run"] == "accepted"] for c in claims}
    wrong = [{"id": c["id"], "scenario": c["scenario"], "label": c["label"],
              "accepted": samples[c["id"]], "note": c.get("note", "")}
             for c in claims if any(v is not None and v != (c["label"] == "supported") for v in samples[c["id"]])]
    return {"claims": len(claims), "supported": sum(c["label"] == "supported" for c in claims),
            "runs": max((len(v) for v in samples.values()), default=0),
            **rates(samples),
            "failed_calls": sum(v is None for vs in samples.values() for v in vs),
            "claims_with_changing_verdict": sum(len({v for v in vs if v is not None}) > 1 for vs in samples.values()),
            "in_the_original_runs": rates(in_run), "wrong": wrong}


# ---------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    from app.config import settings
    from eval.runner import load_scenarios

    ap = argparse.ArgumentParser(prog="python -m eval.steps", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sn = sub.add_parser("snapshot", help="freeze a run's understand output and excerpts")
    sn.add_argument("answers", type=Path)
    sn.add_argument("--out", type=Path, required=True)
    rt_ = sub.add_parser("retrieve", help="retrieval only, from frozen queries (no model calls)")
    rt_.add_argument("--snapshot", type=Path, required=True)
    rt_.add_argument("--split", default="dev", choices=["dev", "held_out", "all"])
    rt_.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                     help="override a retrieval setting of config/pipeline.yaml, e.g. neighbors=0")
    rt_.add_argument("--json", action="store_true", help="also print per-scenario results")
    un = sub.add_parser("understand", help="sample the understand step and measure its queries")
    un.add_argument("--runs", type=int, default=3)
    un.add_argument("--split", default="dev", choices=["dev", "held_out", "all"])
    un.add_argument("--ids", default="")
    un.add_argument("--budget-usd", type=float, default=0.5)
    un.add_argument("--concurrency", type=int, default=1)
    ve = sub.add_parser("verify", help="the verify step on hand-labelled claims")
    ve.add_argument("--claims", type=Path, default=CLAIMS)
    ve.add_argument("--runs", type=int, default=3)
    ve.add_argument("--model", default="", help="verify model (default: the selected one, without fallbacks)")
    ve.add_argument("--budget-usd", type=float, default=0.5)
    ve.add_argument("--concurrency", type=int, default=1)
    ve.add_argument("--out", type=Path, help="also save every verdict per claim (JSON)")
    ve.add_argument("--json", action="store_true", help="also print the claims it got wrong")
    a = ap.parse_args(argv)
    s = settings()

    if a.cmd == "snapshot":
        n = make_snapshot(a.answers, a.out, s.index_dir)
        print(f"snapshot of {n} scenarios -> {a.out}")
        return
    if a.cmd == "verify":
        from app.config import load_models
        from app.llm.budget import BudgetLedger
        from app.runtime import build_runtime
        if a.model and a.model not in load_models(s.models_path):
            ap.error(f"--model {a.model}: not in {s.models_path}")
        rt = build_runtime(s, ledger=BudgetLedger(a.budget_usd))
        chain = [a.model] if a.model else rt.planner.selection["verify"].chain[:1]
        if chain == ["skip"]:
            ap.error("the verify step is skipped in config/selected.yaml: name a model with --model")
        claims = load_claims(a.claims)

        async def go_verify():
            try:
                return await verify_samples(rt.planner, claims, chain, a.runs, a.budget_usd, a.concurrency)
            finally:
                await rt.router.aclose()
        samples = asyncio.run(go_verify())
        rep = verify_report(claims, samples)
        wrong = rep.pop("wrong")
        print(json.dumps({"model": chain[0], **rep}, indent=2))
        if a.out:
            a.out.write_text(json.dumps({"model": chain[0], "claims": a.claims.name, "summary": rep,
                                         "verdicts": {c["id"]: {"label": c["label"], "accepted": samples[c["id"]]}
                                                      for c in claims}}, indent=1) + "\n")
        if a.json:
            print(json.dumps(wrong, indent=1, ensure_ascii=False))
        return
    scenarios = load_scenarios(ROOT / "eval/scenarios.jsonl", a.split)
    if a.split != "dev":
        print(f"note: measuring {a.split} scenarios - tune retrieval on dev only")
    if a.cmd == "retrieve":
        retriever, cfg, _ = _retriever(a.set)
        _, rows = load_snapshot(a.snapshot, s.index_dir)
        scenarios = [x for x in scenarios if x["id"] in rows]
        rep = retrieve_metrics(retriever, scenarios, {k: v["analysis"] for k, v in rows.items()}, load_evidence())
        per = rep.pop("per_scenario")
        print(json.dumps({"settings": {k: cfg[k] for k in sorted(cfg)}, **rep}, indent=2))
        if a.json:
            print(json.dumps(per, indent=1))
        return
    if a.cmd == "understand":
        from app.llm.budget import BudgetLedger
        from app.runtime import build_runtime
        if a.ids:
            want = {i.strip() for i in a.ids.split(",")}
            scenarios = [x for x in scenarios if x["id"] in want]
        rt = build_runtime(s, ledger=BudgetLedger(a.budget_usd))
        retriever, _, _ = _retriever([])

        async def go():
            try:
                return await understand_samples(rt, scenarios, a.runs, a.budget_usd, a.concurrency)
            finally:
                await rt.router.aclose()
        print(json.dumps(understand_report(retriever, scenarios, asyncio.run(go())), indent=2))


if __name__ == "__main__":
    main()
