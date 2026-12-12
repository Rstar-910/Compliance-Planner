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
async def understand_samples(rt, scenarios: list[dict], runs: int, budget_usd: float) -> dict[str, list[dict]]:
    """`runs` understand outputs per scenario, from the understand step's primary model only (no fallback)."""
    from app.llm.budget import RequestBudget
    from app.pipeline import prompts
    from app.pipeline.planner import PipelineError
    chain = rt.planner.selection["understand"].chain[:1]
    out: dict[str, list[dict]] = {}
    sem = asyncio.Semaphore(2)

    async def one(s):
        async with sem:
            try:
                return await rt.planner._json_step("understand", chain, prompts.UNDERSTAND_SYSTEM,
                                                   prompts.understand_user(s["scenario"]),
                                                   RequestBudget(cap_usd=budget_usd), [])
            except PipelineError:
                return {}
    for s in scenarios:
        out[s["id"]] = list(await asyncio.gather(*[one(s) for _ in range(runs)]))
    return out


def understand_report(retriever, scenarios: list[dict], samples: dict[str, list[dict]]) -> dict:
    recalls, spreads, identical = [], [], 0
    for s in scenarios:
        rs = [retrieve_metrics(retriever, [s], {s["id"]: a}, {})["gold_page_recall"] for a in samples[s["id"]]]
        recalls.append(fmean(rs))
        spreads.append(max(rs) - min(rs))
        qs = [json.dumps(a.get("queries")) for a in samples[s["id"]]]
        identical += len(set(qs)) == 1
    return {"scenarios": len(scenarios), "runs_per_scenario": len(next(iter(samples.values()), [])),
            "mean_gold_page_recall": round(fmean(recalls), 4) if recalls else 0,
            "mean_spread_between_samples": round(fmean(spreads), 4) if spreads else 0,
            "scenarios_with_identical_queries": identical}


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
    a = ap.parse_args(argv)
    s = settings()

    if a.cmd == "snapshot":
        n = make_snapshot(a.answers, a.out, s.index_dir)
        print(f"snapshot of {n} scenarios -> {a.out}")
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
                return await understand_samples(rt, scenarios, a.runs, a.budget_usd)
            finally:
                await rt.router.aclose()
        print(json.dumps(understand_report(retriever, scenarios, asyncio.run(go())), indent=2))


if __name__ == "__main__":
    main()
