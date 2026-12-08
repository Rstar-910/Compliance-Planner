"""HTTP service.

POST /v1/plan   {"scenario": "...", "max_cost_usd": 0.05}
GET  /healthz
GET  /v1/usage  global spend / token totals

Errors are always {"error": {"type": "...", "message": "..."}}:
  400 invalid_request | 402 budget_exceeded | 429 rate_limited | 502 upstream_invalid_output
  503 upstream_unavailable | 504 timeout | 500 internal_error
"""
from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.llm.budget import RequestBudget
from app.llm.types import AllModelsFailed, BudgetExceeded
from app.pipeline.planner import PipelineError
from app.runtime import Runtime, build_runtime

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("api")


class PlanRequest(BaseModel):
    scenario: str = Field(min_length=10, max_length=8000)
    max_cost_usd: float | None = Field(default=None, gt=0)


def error(status: int, type_: str, message: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"type": type_, "message": message}},
                        headers=headers)


def create_app(runtime: Runtime | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.rt = runtime or build_runtime()
        app.state.inflight = asyncio.Semaphore(int(os.environ.get("MAX_INFLIGHT", "64")))
        yield
        await app.state.rt.router.aclose()

    app = FastAPI(title="Compliance Planner", version="0.1.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        msg = "; ".join(f"{'.'.join(map(str, e['loc'][1:])) or 'body'}: {e['msg']}" for e in exc.errors())
        return error(400, "invalid_request", msg or "invalid request body")

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception):
        log.exception("unhandled error")
        return error(500, "internal_error", "internal server error")

    @app.get("/healthz")
    async def healthz():
        rt: Runtime = app.state.rt
        return {"status": "ok",
                "models_available": [m for m, c in rt.router.models.items() if c.available],
                "steps": {k: v.chain[:3] for k, v in rt.planner.selection.items()},
                "index_chunks": len(rt.index.chunks)}

    @app.get("/v1/usage")
    async def usage():
        return app.state.rt.ledger.snapshot()

    @app.post("/v1/plan")
    async def plan(req: PlanRequest):
        rt: Runtime = app.state.rt
        server_cap = rt.settings.max_cost_per_request_usd
        cap = min(req.max_cost_usd, server_cap) if req.max_cost_usd else server_cap
        budget = RequestBudget(cap_usd=cap)
        try:
            async with app.state.inflight:
                return await asyncio.wait_for(rt.planner.plan(req.scenario, budget),
                                              rt.settings.request_timeout_s)
        except BudgetExceeded as e:
            return error(402, "budget_exceeded",
                         f"{e} (request cap ${cap:.4f}; spent so far ${budget.spent_usd:.5f})")
        except AllModelsFailed as e:
            if e.kind == "budget_exceeded":
                return error(402, "budget_exceeded", str(e))
            if e.kind in ("rate_limited", "quota_exhausted"):
                return error(429, "rate_limited", "all configured models are rate-limited; retry later",
                             headers={"Retry-After": "10"})
            if e.kind == "timeout":
                return error(504, "timeout", "model providers timed out")
            return error(503, "upstream_unavailable", str(e)[:500])
        except PipelineError as e:
            return error(502, "upstream_invalid_output", str(e))
        except asyncio.TimeoutError:
            return error(504, "timeout", f"request exceeded {rt.settings.request_timeout_s:.0f}s")

    return app


app = create_app()
