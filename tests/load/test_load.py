"""Load and failure tests against the real app (FastAPI + router + ledger + retrieval) with a fake
provider. Time is compressed: a 1 s window stands in for a provider's minute, so "rpm" below means
requests per WINDOW. Every test records its numbers in reports/loadtest.json.

What is checked (guide section 17):
  - 30 and 50 parallel requests: no model ever sees more than its request or token limit in any
    window (measured on the provider side), every request succeeds, and the server's totals equal
    the sum of the per-response X-Cost-USD / token headers exactly;
  - provider failure (500s, 429s, timeouts) -> retries and fallback still answer every request;
  - all providers down -> clean 502; all timing out -> clean 504;
  - total budget running out mid-load -> the rest get 402 and spend never crosses the budget;
  - more load than capacity before the deadline -> 429 with Retry-After, never a 5xx.
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import httpx
import pytest

from app.api import create_app
from app.config import settings as load_settings
from app.llm.budget import BudgetLedger
from app.llm.router import RetryPolicy
from app.llm.types import ProviderError, RateLimitError
from app.runtime import build_runtime
from tests.fake_llm import FakeLLM
from tests.paths import DOCS_DIR, HAS_INDEX, INDEX_DIR

ROOT = Path(__file__).resolve().parents[2]
WINDOW = 1.0
RESULTS: dict[str, dict] = {}
pytestmark = pytest.mark.skipif(not HAS_INDEX, reason="index not built")


@pytest.fixture(scope="module", autouse=True)
def write_report():
    yield
    out = ROOT / "reports/loadtest.json"
    out.parent.mkdir(exist_ok=True)
    old = json.loads(out.read_text()).get("tests", {}) if out.exists() else {}   # a partial run updates, not erases
    out.write_text(json.dumps({"window_s": WINDOW, "note": "1 s window stands in for a provider minute",
                               "tests": {**old, **RESULTS}}, indent=2) + "\n")


@pytest.fixture(scope="module")
def index():
    from app.ingest.index import Index
    return Index(INDEX_DIR, DOCS_DIR)


class Provider:
    """Wraps FakeLLM and records what a provider would see: (model, start time, tokens)."""

    def __init__(self, behaviour=None, latency=0.02):
        self.fake = FakeLLM(latency=latency)
        self.behaviour = behaviour or {}      # model id -> callable(call_number) -> exception | None
        self.seen: list[tuple[str, float, int]] = []
        self.n: dict[str, int] = {}

    async def __call__(self, http, cfg, req):
        self.n[cfg.id] = self.n.get(cfg.id, 0) + 1
        start = time.monotonic()
        fail = self.behaviour.get(cfg.id, lambda n: None)(self.n[cfg.id])
        if fail == "slow":
            await asyncio.sleep(cfg.timeout_s * 1.2 + 1.0)     # past the router's own cut-off
        elif fail is not None:
            self.seen.append((cfg.id, start, 0))
            raise fail
        text, tin, tout = await self.fake(http, cfg, req)
        self.seen.append((cfg.id, start, tin + tout))
        return text, tin, tout

    def peak(self, model: str) -> tuple[int, int]:
        """Most requests and tokens this model received in any WINDOW."""
        ev = sorted((t, tok) for m, t, tok in self.seen if m == model)
        best_n = best_tok = 0
        for i, (t0, _) in enumerate(ev):
            inside = [tok for t, tok in ev[i:] if t < t0 + WINDOW - 1e-3]
            best_n, best_tok = max(best_n, len(inside)), max(best_tok, sum(inside))
        return best_n, best_tok


def models_file(tmp_path, *specs) -> Path:
    """specs: (id, rpm, tpm, price, timeout_s)"""
    lines = ["models:"]
    for id_, rpm, tpm, price, timeout in specs:
        lines.append(f"  - {{id: {id_}, api: openai, base_url: http://x/v1, api_key_env: null, model: {id_},"
                     f" timeout_s: {timeout}, price_per_million_tokens: {{input: {price}, output: {price}}},"
                     f" limits: {{requests_per_minute: {rpm}, tokens_per_minute: {tpm}}}}}")
    p = tmp_path / "models.yaml"
    p.write_text("\n".join(lines) + "\n")
    return p


def make_app(index, tmp_path, provider, specs, total=10.0, request_timeout=30.0, attempts=3):
    s = load_settings().model_copy(update={"selected_path": tmp_path / "none.yaml", "per_request_cap_usd": 1.0,
                                           "request_timeout_s": request_timeout})
    rt = build_runtime(s, ledger=BudgetLedger(total), index=index, models_path=models_file(tmp_path, *specs),
                       call=provider)
    for lim in rt.router.limiters.values():
        lim.window_s = WINDOW
    rt.router.policy = RetryPolicy(max_attempts=attempts, base_delay_s=0.01, max_delay_s=0.05,
                                   max_retry_after_s=0.5, max_queue_wait_s=0.3, deadline_margin_s=0.3)
    return create_app(rt), rt


async def fire(app, n: int) -> list[httpx.Response]:
    scenarios = [json.loads(line)["scenario"] for line in open(ROOT / "eval/scenarios.jsonl")]
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", timeout=120) as c:
            return await asyncio.gather(*(c.post("/v1/plan", json={"scenario": scenarios[i % len(scenarios)]})
                                          for i in range(n)))


def totals_match(rt, responses) -> dict:
    """Server totals vs the sum of what each response reported (headers carry 6 decimals)."""
    cost = sum(float(r.headers["x-cost-usd"]) for r in responses)
    tin = sum(int(r.headers["x-input-tokens"]) for r in responses)
    tout = sum(int(r.headers["x-output-tokens"]) for r in responses)
    snap = rt.ledger.snapshot()
    assert abs(snap["spent_usd"] - cost) <= 1e-6 * len(responses)
    assert (snap["input_tokens"], snap["output_tokens"]) == (tin, tout)
    return {"server_spent_usd": round(snap["spent_usd"], 6), "sum_of_headers_usd": round(cost, 6),
            "server_tokens": [snap["input_tokens"], snap["output_tokens"]], "sum_of_header_tokens": [tin, tout]}


def statuses(responses) -> dict:
    out: dict[str, int] = {}
    for r in responses:
        out[str(r.status_code)] = out.get(str(r.status_code), 0) + 1
    return out


@pytest.mark.parametrize("n", [30, 50])
async def test_parallel_requests_respect_every_limit_and_totals_are_exact(index, tmp_path, n):
    specs = [("a", 40, 60_000, 1.0, 5), ("b", 40, 60_000, 0.5, 5)]
    provider = Provider()
    app, rt = make_app(index, tmp_path, provider, specs)
    t0 = time.monotonic()
    responses = await fire(app, n)
    wall = time.monotonic() - t0
    peaks = {m: provider.peak(m) for m, *_ in specs}
    for m, rpm, tpm, *_ in specs:
        assert peaks[m][0] <= rpm and peaks[m][1] <= tpm, (m, peaks[m])
    assert statuses(responses) == {"200": n}
    RESULTS[f"parallel_{n}"] = {
        "requests": n, "statuses": statuses(responses), "wall_s": round(wall, 2),
        "limits_per_window": {m: {"rpm": rpm, "tpm": tpm} for m, rpm, tpm, *_ in specs},
        "peak_per_window": {m: {"requests": p[0], "tokens": p[1]} for m, p in peaks.items()},
        "calls": dict(provider.n), **totals_match(rt, responses)}


async def test_failing_primary_falls_back_and_every_request_is_answered(index, tmp_path):
    # model a: every 2nd call 500, every 3rd call 429 (Retry-After), every 5th call hangs past its timeout
    def flaky(n):
        if n % 5 == 0:
            return "slow"
        if n % 3 == 0:
            return RateLimitError("429", retry_after=0.05)
        if n % 2 == 0:
            return ProviderError("500", 500)
        return None
    specs = [("a", 100, 10**7, 1.0, 0.2), ("b", 100, 10**7, 0.5, 5)]
    provider = Provider({"a": flaky})
    app, rt = make_app(index, tmp_path, provider, specs)
    responses = await fire(app, 30)
    assert statuses(responses) == {"200": 30}
    served_by = {}
    for r in responses:
        for m in r.json()["usage"]["models"]:
            served_by[m["model"]] = served_by.get(m["model"], 0) + 1
    assert served_by.get("b", 0) > 0 and served_by.get("a", 0) > 0
    RESULTS["provider_failure"] = {"requests": 30, "statuses": statuses(responses), "steps_served_by": served_by,
                                   "calls": dict(provider.n), **totals_match(rt, responses)}


async def test_all_providers_down_gives_clean_502(index, tmp_path):
    down = lambda n: ProviderError("500 upstream exploded", 500)  # noqa: E731
    provider = Provider({"a": down, "b": down})
    app, rt = make_app(index, tmp_path, provider, [("a", 100, 10**7, 1.0, 5), ("b", 100, 10**7, 1.0, 5)])
    responses = await fire(app, 10)
    assert statuses(responses) == {"502": 10}
    body = responses[0].json()["error"]
    assert body["type"] == "upstream_error" and "exploded" not in body["message"]
    RESULTS["all_down"] = {"requests": 10, "statuses": statuses(responses), "message": body["message"],
                           **totals_match(rt, responses)}


async def test_all_providers_timing_out_gives_clean_504(index, tmp_path):
    slow = lambda n: "slow"  # noqa: E731
    provider = Provider({"a": slow, "b": slow})
    app, rt = make_app(index, tmp_path, provider, [("a", 100, 10**7, 1.0, 0.1), ("b", 100, 10**7, 1.0, 0.1)],
                       attempts=2)
    responses = await fire(app, 10)
    assert statuses(responses) == {"504": 10}
    assert responses[0].json()["error"]["type"] == "upstream_timeout"
    # timed-out calls are charged their reservation (the provider may still bill them)
    assert all(float(r.headers["x-cost-usd"]) > 0 for r in responses)
    RESULTS["all_timeout"] = {"requests": 10, "statuses": statuses(responses), **totals_match(rt, responses)}


async def test_total_budget_running_out_mid_load_never_overspends(index, tmp_path):
    # ~$0.0055 per request at this price, worst-case draft reservation ~$0.012: room for ~25 requests
    # on paper, but 30 run at once. 0.5 s calls, so worst-case reservations overlap as real drafts do.
    total = 0.15
    provider = Provider(latency=0.5)
    app, rt = make_app(index, tmp_path, provider, [("a", 1000, 10**8, 1.0, 5)], total=total)
    responses = await fire(app, 30)
    st = statuses(responses)
    spent = rt.ledger.snapshot()["spent_usd"]
    assert set(st) == {"200", "402"} and st["200"] > 0 and st["402"] > 0
    assert spent <= total                  # never crossed
    # Requests wait for other calls' worst-case reservations to settle instead of being refused
    # while money is left (refusing at once answered 12 of 30 and left 40% of this budget unused).
    assert spent >= 0.85 * total
    assert all(r.json()["error"]["type"] == "budget_exceeded" for r in responses if r.status_code == 402)
    RESULTS["budget_exhaustion"] = {"requests": 30, "total_budget_usd": total, "statuses": st,
                                    "budget_used_pct": round(100 * spent / total, 1),
                                    **totals_match(rt, responses)}


async def test_more_load_than_capacity_gets_429_not_5xx(index, tmp_path):
    # 3 requests per window and a 3 s request timeout: 20 requests (60 calls) cannot all fit.
    specs = [("a", 3, 10**7, 1.0, 5)]
    provider = Provider()
    app, rt = make_app(index, tmp_path, provider, specs, request_timeout=3.0)
    responses = await fire(app, 20)
    st = statuses(responses)
    assert set(st) <= {"200", "429"} and st.get("200", 0) > 0 and st.get("429", 0) > 0
    retry_after = sorted({int(r.headers["retry-after"]) for r in responses if r.status_code == 429})
    assert retry_after and all(ra >= 1 for ra in retry_after)
    assert provider.peak("a")[0] <= 3
    RESULTS["over_capacity"] = {"requests": 20, "request_timeout_s": 3.0, "limit_per_window": 3,
                                "statuses": st, "retry_after_values": retry_after,
                                "peak_requests_per_window": provider.peak("a")[0], **totals_match(rt, responses)}


async def test_waiting_for_budget_ends_in_402_before_the_request_times_out(index, tmp_path):
    # One request's slow draft holds a worst-case reservation (~$0.013 at this price: ~9k estimated input
    # tokens + 4,000 output) of an $0.018 budget for 2.5 s. The other request has the money "on paper"
    # (budget - spent >= its draft's worst case), so it waits - but not past its deadline: it must get a clean
    # 402 a little before the 3 s timeout, never a 504. If prompts grow, re-size the budget: it must exceed
    # one draft's worst case + both understand calls, and stay below two drafts' worst cases.
    class SlowDraft(Provider):
        async def __call__(self, http, cfg, req):
            if "Excerpts:" in req.messages[-1]["content"] and not getattr(self, "slowed", False):
                self.slowed = True
                await asyncio.sleep(2.5)
            return await super().__call__(http, cfg, req)
    provider = SlowDraft(latency=0.0)
    app, rt = make_app(index, tmp_path, provider, [("a", 1000, 10**8, 1.0, 30)], total=0.018, request_timeout=3.0)
    t0, took = time.monotonic(), {}

    async def timed(c, i):
        r = await c.post("/v1/plan", json={"scenario": f"A broker wants to offer API algo trading, case {i}."})
        took[r.status_code] = time.monotonic() - t0
        return r
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", timeout=30) as c:
            responses = await asyncio.gather(timed(c, 0), timed(c, 1))
    st = statuses(responses)
    assert st == {"200": 1, "402": 1}, st
    assert 1.7 < took[402] < 2.4          # waited, then gave up 1 s before the 3 s deadline
    assert rt.ledger.snapshot()["spent_usd"] <= 0.018
    RESULTS["budget_wait_deadline"] = {"statuses": st, "seconds_to_402": round(took[402], 2),
                                       **totals_match(rt, responses)}
