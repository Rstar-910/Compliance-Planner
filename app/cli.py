"""Console scripts: ingest, serve, evaluate, optimize."""
from __future__ import annotations

import argparse
import asyncio
import functools
import json
import logging
import os
import sys
from datetime import UTC

from app.config import ROOT, ConfigError, StepSelection, load_models, load_pipeline, settings
from app.llm.budget import BudgetLedger
from app.llm.router import ResponseCache
from app.llm.types import BudgetExceeded

log = logging.getLogger("cli")


def _config_errors(main):
    """Show a bad config file as one clear line (file, entry, field) instead of a traceback."""
    @functools.wraps(main)
    def wrapper(*a, **kw):
        try:
            return main(*a, **kw)
        except ConfigError as e:
            print(f"config error: {e}", file=sys.stderr)
            sys.exit(2)
    return wrapper


def _setup_logging():
    from app.logs import setup_logging
    setup_logging()


def _strongest(models) -> str:
    avail = [m for m, c in models.items() if c.available and not c.judge_only]
    if not avail:
        sys.exit("error: no model in models.yaml has its API key set (see .env.example)")
    def p(m):
        return models[m].price_per_million_tokens
    return max(avail, key=lambda m: p(m).input + 3 * p(m).output)


def _fallback_judge(models) -> str:
    """A judge when the configured one cannot be used: a usable judge_only model (configured to judge),
    else the strongest usable pipeline model."""
    judges = [m for m, c in models.items() if c.available and c.judge_only]
    if judges:
        p = {m: models[m].price_per_million_tokens for m in judges}
        return max(judges, key=lambda m: p[m].input + 3 * p[m].output)
    return _strongest(models)


def _judge_panel(models, pipeline_path, judge: str | None, alternate: str | None):
    """The eval judge: --judge / --judge-alt if given, else config/pipeline.yaml `judge:`. One fixed model,
    plus an alternate that grades answers drafted by the primary judge's own model family.

    A judge named on the command line must be usable. A judge from pipeline.yaml that is not in
    models.yaml or has no API key (someone running with their own models and keys) is replaced by
    _fallback_judge, with a warning; the alternate is then dropped if unusable. The run's report records
    which judge graded and why (panel.note), so results stay comparable only between equal judges."""
    from eval.runner import JudgePanel
    cfg = load_pipeline(pipeline_path).get("judge", {}) or {}

    def problem(m: str) -> str | None:
        if m not in models:
            return f"'{m}' is not in models.yaml"
        return None if models[m].available else f"'{m}' has no API key ({models[m].api_key_env} not set)"

    for flag, m in (("--judge", judge), ("--judge-alt", alternate)):
        if m and problem(m):
            sys.exit(f"error: {flag} {problem(m)}")
    notes = []
    primary = judge or cfg.get("model")
    if not primary or problem(primary):
        fallback = _fallback_judge(models)
        if primary:
            notes.append(f"configured judge {problem(primary)}: {fallback} grades instead")
        primary = fallback
    alt = alternate or cfg.get("alternate")
    if alt and problem(alt):
        notes.append(f"alternate judge {problem(alt)}: none used")
        alt = None
    if alt == primary:
        alt = None
    for n in notes:
        log.warning("judge: %s (set judge: in config/pipeline.yaml, or pass --judge)", n)
    return JudgePanel(primary=primary, alternate=alt, attempts=int(cfg.get("attempts", 3)),
                      families={k: v.family_name for k, v in models.items()}, note="; ".join(notes))


def _judge_record(panel) -> dict:
    """How a report states its judge."""
    return {"primary": panel.primary, "alternate": panel.alternate, **({"note": panel.note} if panel.note else {})}


# ---------------------------------------------------------------- ingest
@_config_errors
def ingest_main():
    _setup_logging()
    from app.ingest.index import build_index
    s = settings()
    meta = build_index(s.docs_dir, s.index_dir)
    print(f"indexed {len(meta['files'])} documents into {meta['n_chunks']} chunks at {s.index_dir}")


# ---------------------------------------------------------------- serve
@_config_errors
def serve_main():
    import uvicorn
    load_models(settings().models_path)   # fail at startup, with a clear message, on a bad models.yaml
    uvicorn.run("app.api:app", host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "8000")),
                workers=1)


# ---------------------------------------------------------------- evaluate
@_config_errors
def _run_metadata(s, args) -> dict:
    """What produced these numbers, so a report can be traced back: code version, config file hashes, flags.
    Taken when the run starts: the code and configs may change while a long run is going."""
    import hashlib
    import subprocess
    from datetime import datetime

    def sha(path):
        try:
            return hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        except OSError:
            return None

    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, timeout=5).stdout.strip() or None
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                    capture_output=True, text=True, timeout=5).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        commit, dirty = None, None
    return {"started_utc": datetime.now(UTC).isoformat(timespec="seconds"), "git_commit": commit,
            "uncommitted_changes": dirty, "eval_file": args.eval, "split": args.split, "limit": args.limit,
            "ids": getattr(args, "ids", "") or None, "no_fallback": bool(getattr(args, "no_fallback", False)),
            "max_retries": s.max_retries,
            "cache": args.cache, "config_sha256": {p.name: sha(p) for p in (s.models_path, s.pipeline_path,
                                                                           s.selected_path)},
            "scenarios_sha256": sha(ROOT / args.eval)}


def evaluate_main():
    _setup_logging()
    ap = argparse.ArgumentParser(prog="python -m eval.run", description="Run the planner on the eval set and score it.")
    ap.add_argument("--eval", default="eval/scenarios.jsonl")
    ap.add_argument("--out", default="reports/eval.csv")
    ap.add_argument("--limit", type=int, default=0, help="only the first N scenarios")
    ap.add_argument("--ids", default="", help="only these scenario ids, comma-separated (e.g. to re-run a few)")
    ap.add_argument("--replay", default="",
                    help="snapshot from `python -m eval.steps snapshot`: replay its saved understand output and "
                         "excerpts, so only draft + verify run (step-wise evaluation)")
    ap.add_argument("--no-fallback", action="store_true",
                    help="measure the selected model per step only: no fallback models (an answer that cannot be "
                         "made fails instead; combine with MAX_RETRIES for flaky providers)")
    ap.add_argument("--split", default="all", choices=["dev", "held_out", "all"],
                    help="which scenarios: dev (tuned on), held_out (never tuned on) or all (reported per split)")
    ap.add_argument("--judge", default=None, help="judge model id (default: pipeline.yaml judge.model)")
    ap.add_argument("--judge-alt", default=None,
                    help="judge for answers drafted by the judge's own family (default: judge.alternate)")
    ap.add_argument("--budget-usd", type=float, default=float(os.environ.get("EVAL_BUDGET_USD", "3")),
                    help="hard cap on money this run may spend (pipeline + judge)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--cache", action="store_true", help="reuse cached model responses (latency then nominal)")
    ap.add_argument("--queue-wait", type=float, default=120.0,
                    help="max seconds to wait for a rate-limit slot before falling back")
    args = ap.parse_args()

    from app.runtime import build_runtime
    from eval.runner import evaluate, load_scenarios, write_run

    s = settings().model_copy(update={"max_queue_wait_s": args.queue_wait})
    scenarios = load_scenarios(ROOT / args.eval, args.split)
    if args.ids:
        wanted = {i.strip() for i in args.ids.split(",") if i.strip()}
        unknown = wanted - {sc["id"] for sc in scenarios}
        if unknown:
            sys.exit(f"error: unknown scenario id(s) for split '{args.split}': {', '.join(sorted(unknown))}")
        scenarios = [sc for sc in scenarios if sc["id"] in wanted]
    if args.limit:
        scenarios = scenarios[: args.limit]
    frozen = None
    if args.replay:
        from eval.steps import frozen_inputs, load_snapshot
        try:
            snap_meta, rows = load_snapshot(ROOT / args.replay, s.index_dir)
            frozen = frozen_inputs(rows, scenarios)
        except ValueError as e:
            sys.exit(f"error: --replay {args.replay}: {e}")
    run_meta = _run_metadata(s, args)
    if frozen is not None:
        run_meta["replay"] = {"snapshot": args.replay, **snap_meta}
    cache = ResponseCache(ROOT / "reports/cache/llm_cache.jsonl") if args.cache else None
    rt = build_runtime(s, ledger=BudgetLedger(args.budget_usd), cache=cache)
    panel = _judge_panel(rt.router.models, s.pipeline_path, args.judge, args.judge_alt)

    async def go():
        try:
            selection = ({k: StepSelection(model=v.model) for k, v in rt.planner.selection.items()}
                         if args.no_fallback else None)
            return await evaluate(rt, scenarios, panel, selection=selection, concurrency=args.concurrency,
                                  per_answer_cap=s.per_request_cap_usd, frozen=frozen)
        finally:
            await rt.router.aclose()

    try:
        summary = asyncio.run(go())
    except BudgetExceeded as e:
        sys.exit(f"evaluation stopped: {e}")
    out = ROOT / args.out
    row = write_run(out, summary, scenarios, {
        "models": {k: v.chain[:1] for k, v in rt.planner.selection.items()},
        "judge": _judge_record(panel),
        "eval_spend_usd": round(rt.ledger.spent_usd, 6), "run": run_meta})
    print(json.dumps(row, indent=2))
    print(f"per-scenario results: {out}")


async def probe_models(rt, models) -> dict[str, str]:
    """One tiny call per available model (through the router: retries, limits and budget apply).
    Models that still fail are left out of the search instead of poisoning it."""
    from app.llm.budget import RequestBudget
    from app.llm.types import AllModelsFailed, ChatRequest
    req = ChatRequest(messages=[{"role": "user", "content": 'Reply with the JSON object {"ok": true}'}],
                      max_tokens=50, json_mode=True)
    bad = {}

    async def one(m):
        # A transient outage (DNS blip, 503 burst) must not exclude a model: 3 rounds, 20 s apart.
        for round_ in range(3):
            b = rt.router.breakers[m]
            b.consecutive, b.open_until = 0, 0.0   # each round gets a real attempt
            try:
                await rt.router.chat("probe", [m], req, RequestBudget(cap_usd=None))
                bad.pop(m, None)
                return
            except (AllModelsFailed, BudgetExceeded) as e:
                bad[m] = str(e)
                if round_ < 2:
                    await asyncio.sleep(20)

    await asyncio.gather(*[one(m) for m, c in models.items() if c.available])
    for b in rt.router.breakers.values():   # probe failures shouldn't leave breakers open
        b.consecutive, b.open_until = 0, 0.0
    return bad


# ---------------------------------------------------------------- optimize
@_config_errors
def optimize_main():
    _setup_logging()
    ap = argparse.ArgumentParser(prog="python -m optimize",
                                 description="Search the cheapest model per step that meets a quality bar.")
    ap.add_argument("--eval", default="eval/scenarios.jsonl")
    ap.add_argument("--min-quality", type=float, default=0.8)
    ap.add_argument("--budget-usd", type=float, default=5.0, help="hard cap on money the search may spend")
    ap.add_argument("--judge", default=None, help="judge model id (default: pipeline.yaml judge.model)")
    ap.add_argument("--judge-alt", default=None, help="judge for answers drafted by the judge's own family")
    ap.add_argument("--dev-size", type=int, default=6)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--selected-out", default="config/selected.yaml")
    ap.add_argument("--report", default="reports/optimize.csv")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--reference", default=None, help="model for the reference run (default: priciest healthy)")
    ap.add_argument("--queue-wait", type=float, default=900.0,
                    help="max seconds to wait for a rate-limit slot (no fallbacks while measuring)")
    ap.add_argument("--exclude", nargs="*", default=[], help="model ids to leave out of the search")
    args = ap.parse_args()

    from app.pipeline.planner import STEPS
    from app.runtime import build_runtime
    from eval.runner import QuotaExhausted, evaluate, load_scenarios
    from optimize.search import ModelSearch, write_report, write_selected

    s = settings().model_copy(update={"max_queue_wait_s": args.queue_wait})
    scenarios = load_scenarios(ROOT / args.eval, "dev")   # held-out scenarios are never searched on
    ledger = BudgetLedger(args.budget_usd)
    cache = None if args.no_cache else ResponseCache(ROOT / "reports/cache/llm_cache.jsonl")
    rt = build_runtime(s, ledger=ledger, cache=cache)
    panel = _judge_panel(rt.router.models, s.pipeline_path, args.judge, args.judge_alt)
    # Judge-only models are graders, never candidates.
    models = {k: v for k, v in rt.router.models.items() if k not in set(args.exclude) and not v.judge_only}
    optional = {k for k, v in load_pipeline(s.pipeline_path).get("steps", {}).items() if v.get("optional")}

    async def eval_fn(combo: dict[str, str], subset: list[dict]):
        # No fallbacks while measuring: a failing model must count as a failure, not be hidden.
        selection = {step: StepSelection(model=m) for step, m in combo.items()}
        return await evaluate(rt, subset, panel, selection=selection, concurrency=args.concurrency,
                              per_answer_cap=None)

    async def go():
        try:
            unhealthy = await probe_models(rt, models)
            for m, why in unhealthy.items():
                log.warning("excluding %s from the search: %s", m, why[:160])
            search = ModelSearch(models, STEPS, optional, eval_fn, spent=lambda: ledger.spent_usd,
                                 budget_usd=args.budget_usd, min_quality=args.min_quality,
                                 dev_size=args.dev_size, reference_model=args.reference, unhealthy=unhealthy,
                                 quota=lambda m: rt.router.limiters[m].day_remaining(),
                                 stop_exceptions=(BudgetExceeded, QuotaExhausted))
            return search, await search.run(scenarios)
        finally:
            await rt.router.aclose()

    search, result = asyncio.run(go())
    selection = search.fallbacks(result.selected)
    ref = next((t for t in search.trials if t.status == "reference"), None)
    chosen = next((t for t in reversed(search.trials) if t.stage == "full" and t.combo == result.selected), ref)
    meta = {"min_quality": args.min_quality, "met_bar": result.met_bar,
            "judge": _judge_record(panel),
            "search_spend_usd": round(ledger.spent_usd, 6),
            "reference_cost_per_answer": ref.cost_per_answer if ref else None,
            "selected_cost_per_answer": chosen.cost_per_answer if chosen else None,
            "selected_quality": chosen.quality if chosen else None}
    write_report(ROOT / args.report, search.trials, STEPS, args.min_quality)
    if result.interrupted and ref is None:
        # The reference never completed: keep the existing selected.yaml untouched.
        print(f"stopped early ({result.interrupted}) before the reference run finished; {args.selected_out} "
              f"unchanged. Re-run the same command later: answers so far are cached and reused.")
        sys.exit(3)
    extra = {k: v for k, v in meta.items() if k not in ("min_quality", "selected_quality")}
    write_selected(ROOT / args.selected_out, selection, args.min_quality, chosen,
                   {**extra, "interrupted": result.interrupted or None})
    print(json.dumps({"selected": result.selected, **meta}, indent=2))
    print(f"wrote {args.selected_out} and {args.report} ({len(search.trials)} rows)")
    if result.interrupted:
        print(f"stopped early ({result.interrupted}); best validated combination so far written. "
              f"Re-run the same command later to continue: cached answers are reused.")
        sys.exit(3)
    if not result.met_bar:
        sys.exit(2)
