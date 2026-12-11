"""HTTP service.

POST /v1/plan    {"scenario": "...", "max_cost_usd": 0.05}
GET  /health     liveness + available models (/healthz is an alias)
GET  /v1/models  loaded models (prices, limits, key present?) and the model chain per step
GET  /v1/usage   global spend / token totals
GET  /          minimal demo UI (app/static/index.html); /documents/<file> serves the source PDFs

The success body has exactly the assignment's shape: plan, not_allowed, open_questions and usage
(cost_usd, input_tokens, output_tokens, latency_ms, models). Everything else travels in headers.

Errors are always {"error": {"type": "...", "message": "..."}}, including unknown paths and methods:
  422 invalid_request     bad or missing input
  404 not_found / 405 method_not_allowed
  402 budget_exceeded     a call would cross the per-request cap or the total budget (checked before calling)
  429 rate_limited        every usable model is rate-limited and waiting would exceed the timeout
  502 upstream_error      all providers failed, or their output could not be parsed after one repair
  503 service_unavailable no usable model (e.g. no API key set) or index not loaded
  504 upstream_timeout    all models timed out after retries and fallback, or the request timed out
  500 internal_error      unexpected bug

Every /v1/plan response, success or error, carries:
  X-Request-ID      the client's X-Request-ID if it sent a safe one (<= 64 of [A-Za-z0-9._-]), else a new id
  X-Cost-USD        what this request spent (including failed, retried and timed-out calls)
  X-Input-Tokens / X-Output-Tokens
  X-As-Of-Date      the date whose rules in force were applied (AS_OF_DATE)
and a successful one also:
  X-Verification    what verification did, as compact JSON: citations checked, quotes not found, claims the
                    LLM check rejected, superseded citations redirected, quotes trimmed ...
"""
from __future__ import annotations

import asyncio
import csv
import json
import logging
import math
import os
import re
import time
import unicodedata
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import yaml
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import ROOT
from app.config import settings as get_settings
from app.llm.budget import RequestBudget
from app.llm.types import AllModelsFailed, BudgetExceeded
from app.logs import request_id as request_id_var
from app.logs import setup_logging
from app.pipeline.planner import PipelineError
from app.runtime import Runtime, build_runtime

setup_logging()
log = logging.getLogger("api")
STATIC_DIR = Path(__file__).resolve().parent / "static"


class PlanRequest(BaseModel):
    scenario: str = Field(min_length=10, max_length=5000)
    max_cost_usd: float | None = Field(default=None, gt=0)

    @field_validator("scenario", mode="before")
    @classmethod
    def _trim(cls, v):
        return v.strip() if isinstance(v, str) else v

    @field_validator("scenario")
    @classmethod
    def _english(cls, v: str) -> str:
        # The documents (and so citations and quotes) are English. Text in mostly non-Latin script is
        # rejected with a clear message rather than answered badly; Latin-script text mixing in
        # Hindi words passes.
        letters = [c for c in v if c.isalpha()]
        latin = sum(1 for c in letters if c.isascii() or "LATIN" in unicodedata.name(c, ""))
        if letters and latin < 0.5 * len(letters):
            raise ValueError("scenario must be in English (the source documents are English)")
        return v


def error(status: int, type_: str, message: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"type": type_, "message": message}},
                        headers=headers)


_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def request_id_from(request: Request) -> str:
    rid = request.headers.get("x-request-id", "")
    return rid if _SAFE_ID.match(rid) else uuid.uuid4().hex[:16]


def usage_headers(rid: str, budget: RequestBudget) -> dict:
    return {"X-Request-ID": rid, "X-Cost-USD": f"{budget.spent_usd:.6f}",
            "X-Input-Tokens": str(budget.input_tokens), "X-Output-Tokens": str(budget.output_tokens)}


def create_app(runtime: Runtime | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.rt = runtime or build_runtime()
        app.state.inflight = asyncio.Semaphore(int(os.environ.get("MAX_INFLIGHT", "64")))
        yield
        await app.state.rt.router.aclose()

    app = FastAPI(title="Compliance Planner", version="0.1.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        msg = "; ".join(f"{'.'.join(map(str, e['loc'][1:])) or 'body'}: {e['msg']}" for e in exc.errors())
        return error(422, "invalid_request", msg or "invalid request body",
                     headers=usage_headers(request_id_from(request), RequestBudget(cap_usd=0)))

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException):
        # Unknown paths, wrong methods, missing files: the same error shape as everything else.
        types = {404: "not_found", 405: "method_not_allowed"}
        return error(exc.status_code, types.get(exc.status_code, "http_error"), str(exc.detail),
                     headers=getattr(exc, "headers", None))

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception):
        log.exception("unhandled error")
        return error(500, "internal_error", "internal server error")

    @app.get("/health")
    @app.get("/healthz", include_in_schema=False)
    async def health():
        rt: Runtime = app.state.rt
        return {"status": "ok",
                "models_available": [m for m, c in rt.router.models.items() if c.available],
                "steps": {k: v.chain[:3] for k, v in rt.planner.selection.items()},
                "index_chunks": len(rt.index.chunks)}

    @app.get("/v1/models")
    async def models():
        rt: Runtime = app.state.rt
        return {"models": [{"id": m, "api": c.api, "model": c.model, "key_set": c.available,
                            "judge_only": c.judge_only,
                            "price_per_million_tokens": c.price_per_million_tokens.model_dump(),
                            "limits": c.limits.model_dump(exclude_none=True)}
                           for m, c in rt.router.models.items()],
                "steps": {k: {"model": v.model, "fallbacks": v.fallbacks} for k, v in rt.planner.selection.items()}}

    @app.get("/v1/usage")
    async def usage():
        return app.state.rt.ledger.snapshot()

    # ---------------------------------------------------------------- minimal UI (for demos)
    @app.get("/", include_in_schema=False)
    async def ui():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/ui/examples", include_in_schema=False)
    async def examples():
        """A few eval scenarios to try in the UI."""
        path = ROOT / "eval/scenarios.jsonl"
        if not path.exists():
            return []
        rows = [json.loads(line) for line in open(path) if line.strip()]
        picks = [r for r in rows if r["id"] in ("S01", "S02", "S03", "S07", "S10", "U03")] or rows[:6]
        return [{"id": r["id"], "category": r["category"], "scenario": r["scenario"]} for r in picks]

    @app.get("/ui/saved", include_in_schema=False)
    async def saved(id: str = "S03"):
        """A real answer saved by an earlier `evaluate` run, so a demo needn't wait for the models."""
        for name in ("eval.answers.jsonl", "diag_eval.answers.jsonl"):
            p = ROOT / "reports" / name
            if not p.exists():
                continue
            rows = [json.loads(line) for line in open(p) if line.strip()]
            for r in sorted(rows, key=lambda r: r["id"] != id):   # requested id first
                if r.get("ok") and r.get("answer"):
                    scen = next((json.loads(line)["scenario"] for line in open(ROOT / "eval/scenarios.jsonl")
                                 if json.loads(line)["id"] == r["id"]), "")
                    return {"id": r["id"], "scenario": scen, "source": f"reports/{name}", "answer": r["answer"]}
        return JSONResponse(status_code=404,
                            content={"error": {"type": "not_found", "message": "no saved answers yet"}})

    @app.get("/ui/reports", include_in_schema=False)
    async def reports():
        """Latest optimize table + eval summary, if they exist (read-only)."""
        out: dict = {"optimize": [], "eval": None, "selected": None, "documents": []}
        rep = ROOT / "reports/optimize.csv"
        if rep.exists():
            with open(rep) as f:
                out["optimize"] = list(csv.DictReader(f))
        for name in ("eval.summary.json", "diag_eval.summary.json"):
            p = ROOT / "reports" / name
            if p.exists():
                out["eval"] = {"file": name, **json.loads(p.read_text())}
                break
        sel = app.state.rt.settings.selected_path
        if sel.exists():
            out["selected"] = yaml.safe_load(sel.read_text())
        keep = ("issuer", "date", "title", "status")
        out["documents"] = [{"file": d, **{k: str(v) for k, v in m.items() if k in keep}}
                            for d, m in sorted(app.state.rt.index.registry.items())]
        return out

    docs_dir = get_settings().docs_dir
    if docs_dir.exists():   # source PDFs, so citations can link to the exact page (#page=N)
        app.mount("/documents", StaticFiles(directory=docs_dir), name="documents")

    @app.post("/v1/plan")
    async def plan(req: PlanRequest, request: Request):
        rt: Runtime = app.state.rt
        rid = request_id_from(request)
        token = request_id_var.set(rid)       # every log line of this request carries the id
        t0 = time.perf_counter()
        server_cap = rt.settings.per_request_cap_usd
        cap = min(req.max_cost_usd, server_cap) if req.max_cost_usd else server_cap
        budget = RequestBudget(cap_usd=cap, deadline=time.monotonic() + rt.settings.request_timeout_s)
        try:
            try:
                resp = await _run_plan(rt, req, budget, cap)
            except Exception:
                log.exception("unhandled error")
                resp = error(500, "internal_error", "internal server error")
            resp.headers.update(usage_headers(rid, budget))
            resp.headers["X-As-Of-Date"] = str(rt.index.as_of)
            log.info("POST /v1/plan -> %d cost=$%.6f tokens=%d/%d calls=%d %.0fms", resp.status_code,
                     budget.spent_usd, budget.input_tokens, budget.output_tokens, len(budget.calls),
                     (time.perf_counter() - t0) * 1000)
            return resp
        finally:
            request_id_var.reset(token)

    async def _run_plan(rt: Runtime, req: PlanRequest, budget: RequestBudget, cap: float) -> JSONResponse:
        try:
            async with app.state.inflight:
                result = await asyncio.wait_for(rt.planner.plan(req.scenario, budget), rt.settings.request_timeout_s)
            # The body keeps exactly the assignment's usage fields; the planner's extras go to headers.
            verification = result["usage"].pop("verification", {})
            result["usage"].pop("as_of_date", None)
            return JSONResponse(result, headers={"X-Verification": json.dumps(verification, separators=(",", ":"))})
        except BudgetExceeded as e:
            return error(402, "budget_exceeded",
                         f"{e} (request cap ${cap:.4f}; spent so far ${budget.spent_usd:.5f})")
        except AllModelsFailed as e:
            if e.kind == "budget_exceeded":
                return error(402, "budget_exceeded", str(e))
            if e.kind in ("rate_limited", "quota_exhausted"):
                wait = math.ceil(e.retry_after) if e.retry_after else 10
                return error(429, "rate_limited", "all configured models are at their rate limits and none "
                             f"would have capacity before the {rt.settings.request_timeout_s:.0f}s request timeout",
                             headers={"Retry-After": str(max(1, wait))})
            if e.kind == "upstream_timeout":
                return error(504, "upstream_timeout", "model providers timed out after retries and fallback")
            log.warning("%s", e)              # full detail (redacted) for operators
            if e.kind == "no_model":
                return error(503, "service_unavailable", f"no usable model: {e.public_summary()}")
            return error(502, "upstream_error", e.public_summary())
        except PipelineError as e:
            return error(502, "upstream_error", str(e))
        except TimeoutError:
            return error(504, "upstream_timeout", f"request exceeded {rt.settings.request_timeout_s:.0f}s")

    return app


app = create_app()
