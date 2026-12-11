import httpx
import pytest
from compliance_planner_client import (
    AsyncPlannerClient,
    BudgetExceededError,
    ConnectionError,
    InvalidRequestError,
    PlannerClient,
    PlanResponse,
    RateLimitedError,
    ServerError,
    TimeoutError,
)

OK = {
    "plan": [{"step": "Register the algo", "why": "rule",
              "citations": [{"document": "05_x.pdf", "page": 9, "quote": "members will need to register each algo"}]}],
    "not_allowed": [{"what": "shared key", "alternative": "per-client key",
                     "citations": [{"document": "01_x.pdf", "page": 3, "quote": "not permit open APIs"}]}],
    "open_questions": [{"question": "?", "why_unclear": "not covered"}],
    "usage": {"cost_usd": 0.01, "input_tokens": 100, "output_tokens": 50, "latency_ms": 1200.0,
              "models": [{"step": "draft", "model": "m"}]},
}
HEADERS = {"X-Request-ID": "req-1", "X-As-Of-Date": "2026-12-11",
           "X-Verification": '{"llm_check":"done","bad_quotes":1}'}
SCEN = "A broker wants to offer API trading to retail clients."


def err(status, type_, headers=None):
    return httpx.Response(status, json={"error": {"type": type_, "message": f"{type_} happened"}}, headers=headers)


class Script:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        r = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(r, Exception):
            raise r
        return r


def sync_client(script, **kw):
    return PlannerClient("http://svc", transport=httpx.MockTransport(script), backoff_base=0.001, **kw)


def async_client(script, **kw):
    return AsyncPlannerClient("http://svc", transport=httpx.MockTransport(script), backoff_base=0.001, **kw)


def test_sync_success_typed():
    s = Script(httpx.Response(200, json=OK, headers=HEADERS))
    with sync_client(s) as c:
        r = c.plan(SCEN, max_cost_usd=0.05)
    assert isinstance(r, PlanResponse)
    assert r.plan[0].citations[0].page == 9 and r.usage.models[0].model == "m"
    assert r.request_id == "req-1" and r.as_of_date == "2026-12-11"           # from response headers
    assert r.verification == {"llm_check": "done", "bad_quotes": 1}
    assert s.requests[0].url.path == "/v1/plan"
    import json
    assert json.loads(s.requests[0].content) == {"scenario": SCEN, "max_cost_usd": 0.05}


def test_extra_fields_are_tolerated():
    r = PlanResponse.model_validate({**OK, "usage": {**OK["usage"], "new_field": {"x": 1}}})
    assert r.usage.model_extra["new_field"] == {"x": 1}          # a newer server's fields don't break the client


def test_validates_request_locally():
    with pytest.raises(ValueError):
        sync_client(Script(httpx.Response(200, json=OK))).plan("short")


@pytest.mark.parametrize("status,type_,exc", [
    (422, "invalid_request", InvalidRequestError),
    (402, "budget_exceeded", BudgetExceededError),
    (504, "upstream_timeout", TimeoutError),
    (500, "internal_error", ServerError),
])
def test_non_retryable_errors_raise_immediately(status, type_, exc):
    s = Script(err(status, type_))
    with pytest.raises(exc) as ei:
        sync_client(s).plan(SCEN)
    assert len(s.requests) == 1 and ei.value.status == status and ei.value.error_type == type_


def test_retries_rate_limit_then_succeeds_honouring_retry_after(monkeypatch):
    slept = []
    monkeypatch.setattr("compliance_planner_client.client.time.sleep", slept.append)
    s = Script(err(429, "rate_limited", {"Retry-After": "2"}), err(503, "service_unavailable"),
               httpx.Response(200, json=OK))
    r = sync_client(s).plan(SCEN)
    assert r.plan and len(s.requests) == 3 and slept[0] == 2.0


def test_gives_up_after_max_retries():
    s = Script(err(429, "rate_limited", {"Retry-After": "0"}))
    with pytest.raises(RateLimitedError):
        sync_client(s, max_retries=2).plan(SCEN)
    assert len(s.requests) == 3


def test_connection_error_retried_then_raised():
    s = Script(httpx.ConnectError("refused"))
    with pytest.raises(ConnectionError):
        sync_client(s, max_retries=1).plan(SCEN)
    assert len(s.requests) == 2


def test_client_timeout_maps_to_timeout_error():
    s = Script(httpx.ReadTimeout("slow"))
    with pytest.raises(TimeoutError):
        sync_client(s).plan(SCEN)


async def test_async_success_and_parallel():
    import asyncio
    s = Script(httpx.Response(200, json=OK))
    async with async_client(s) as c:
        rs = await asyncio.gather(*[c.plan(SCEN) for _ in range(25)])
    assert len(rs) == 25 and all(r.not_allowed[0].what == "shared key" for r in rs)


async def test_async_retry_and_budget_error():
    s = Script(err(503, "service_unavailable"), httpx.Response(200, json=OK))
    async with async_client(s) as c:
        assert (await c.plan(SCEN)).plan
    s2 = Script(err(402, "budget_exceeded"))
    async with async_client(s2) as c:
        with pytest.raises(BudgetExceededError):
            await c.plan(SCEN)


def test_request_id_is_stable_across_retries_and_errors_carry_cost():
    s = Script(err(429, "rate_limited", {"Retry-After": "0", "X-Request-ID": "abc", "X-Cost-USD": "0.000000"}),
               err(402, "budget_exceeded", {"X-Request-ID": "abc", "X-Cost-USD": "0.012300"}))
    with sync_client(s) as c, pytest.raises(BudgetExceededError) as e:
        c.plan(SCEN, request_id="abc")
    assert [r.headers["x-request-id"] for r in s.requests] == ["abc", "abc"]
    assert e.value.request_id == "abc" and e.value.cost_usd == pytest.approx(0.0123)


def test_success_exposes_request_id_and_generates_one():
    s = Script(httpx.Response(200, json=OK, headers={"X-Request-ID": "srv1"}))
    with sync_client(s) as c:
        r = c.plan(SCEN)
    assert r.request_id == "srv1" and len(s.requests[0].headers["x-request-id"]) == 16
