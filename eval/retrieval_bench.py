"""Offline retrieval benchmark: gold-page recall of the retriever, no LLM calls.

    python -m eval.retrieval_bench [reports/diag_eval.answers.jsonl]

Uses the understand-step queries recorded in an evaluate run's answers file (so retrieval is
measured with realistic queries), falling back to the scenario text alone.
Recall = share of gold key points (with citations) whose gold page (exact) is among the excerpts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from app.config import load_pipeline, settings
from app.ingest.index import Index
from app.retrieve import Retriever
from eval.runner import load_scenarios

ROOT = Path(__file__).resolve().parent.parent


def queries_for(scenario: dict, analysis: dict | None) -> list[str]:
    a = analysis or {}
    q = [str(x) for x in (a.get("queries") or []) if x][:6]
    q += [str(x) for x in (a.get("issues") or [])][:3]
    return [scenario["scenario"]] + q


def run(retriever: Retriever, scenarios: list[dict], analyses: dict) -> tuple[float, list[str]]:
    hit = total = 0
    misses = []
    for s in scenarios:
        got = {(r.chunk.document, r.chunk.page) for r in retriever.search(queries_for(s, analyses.get(s["id"])))}
        for p in s["must_include"]:
            gold = {(c["document"], c["page"]) for c in p["citations"]}
            if not gold:
                continue
            total += 1
            if gold & got:
                hit += 1
            else:
                misses.append(f"{s['id']}: {p['point'][:90]}")
    return hit / max(1, total), misses


def main():
    answers = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reports/diag_eval.answers.jsonl"
    analyses = {}
    if answers.exists():
        for line in open(answers):
            r = json.loads(line)
            analyses[r["id"]] = (r.get("trace") or {}).get("analysis")
    # dev only: retrieval is tuned with this tool, and held-out scenarios must stay unseen
    scenarios = load_scenarios(ROOT / "eval/scenarios.jsonl", "dev")
    s = settings()
    index = Index(s.index_dir, s.docs_dir)
    r = load_pipeline(s.pipeline_path).get("retrieval", {})
    retr = Retriever(index, **{k: v for k, v in r.items()})
    recall, misses = run(retr, scenarios, analyses)
    print(f"gold-page recall with config/pipeline.yaml retrieval settings: {recall:.1%}")
    for m in misses:
        print("  miss", m)


if __name__ == "__main__":
    main()
