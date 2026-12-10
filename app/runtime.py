"""Builds the object graph shared by the API server, `evaluate` and `optimize`."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from app.config import Settings, load_models, load_pipeline, load_selection
from app.config import settings as get_settings
from app.ingest.index import Index, build_index, is_stale
from app.llm.budget import BudgetLedger
from app.llm.router import LLMRouter, ResponseCache, RetryPolicy
from app.pipeline.planner import STEPS, Planner
from app.retrieve import Retriever

log = logging.getLogger("runtime")


@dataclass
class Runtime:
    settings: Settings
    router: LLMRouter
    ledger: BudgetLedger
    index: Index
    planner: Planner
    pipeline_cfg: dict


def ensure_index(s: Settings) -> Index:
    if is_stale(s.index_dir, s.docs_dir):
        log.warning("index missing or stale - building it now (normally done at image build time)")
        build_index(s.docs_dir, s.index_dir)
    return Index(s.index_dir, s.docs_dir, as_of=s.as_of_date)


def build_runtime(s: Settings | None = None, ledger: BudgetLedger | None = None,
                  cache: ResponseCache | None = None, index: Index | None = None,
                  models_path: Path | None = None, call=None) -> Runtime:
    s = s or get_settings()
    models = load_models(models_path or s.models_path)
    pipeline_cfg = load_pipeline(s.pipeline_path)
    selection = load_selection(s.selected_path, models, STEPS)
    if ledger is None:
        ledger = BudgetLedger(s.total_budget_usd, persist_path=s.ledger_path)
    kw = {"call": call} if call else {}
    router = LLMRouter(models, ledger, policy=RetryPolicy(max_attempts=s.max_retries + 1,
                                                        max_queue_wait_s=s.max_queue_wait_s,
                                                        max_retry_after_s=min(s.max_queue_wait_s, 120.0)),
                       breaker_failures=s.breaker_failures, breaker_cooldown_s=s.breaker_cooldown_s,
                       cache=cache, **kw)
    index = index or ensure_index(s)
    r = pipeline_cfg.get("retrieval", {})
    retriever = Retriever(index, top_per_query=r.get("top_per_query", 30), max_chunks=r.get("max_chunks", 14),
                          per_page=r.get("per_page", 2), superseded_weight=r.get("superseded_weight", 0.5),
                          uncertain_weight=r.get("uncertain_weight", 0.8),
                          neighbors=r.get("neighbors", 0))
    planner = Planner(router, index, retriever, selection, pipeline_cfg)
    return Runtime(s, router, ledger, index, planner, pipeline_cfg)
