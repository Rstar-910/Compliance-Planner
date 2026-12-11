import asyncio
import time

import httpx
import pytest

from app.config import Limits, ModelConfig, Price
from app.llm.budget import BudgetLedger, RequestBudget
from app.llm.providers import call_anthropic, call_openai
from app.llm.ratelimit import RateLimiter
from app.llm.router import LLMRouter, ResponseCache, RetryPolicy
from app.llm.types import (
    AllModelsFailed,
    BudgetExceeded,
    ChatRequest,
    LLMTimeout,
    ProviderError,
    RateLimitError,
)


def mk(id_, price_in=1.0, price_out=2.0, rpm=1000, tpm=10_000_000, **kw):
    return ModelConfig(id=id_, api="openai", base_url="http://fake/v1", model=id_,
                       price_per_million_tokens=Price(input=price_in, output=price_out),
                       limits=Limits(requests_per_minute=rpm, tokens_per_minute=tpm), **kw)


REQ = ChatRequest(messages=[{"role": "user", "content": "x" * 300}], max_tokens=100)
FAST = RetryPolicy(max_attempts=3, base_delay_s=0.001, max_delay_s=0.01, max_queue_wait_s=5)


# ---------------------------------------------------------------- rate limiter
async def test_limiter_never_exceeds_rpm():
    lim = RateLimiter(rpm=5, tpm=10**9, window_s=0.3)
    stamps = []

    async def one():
        await lim.acquire(1)
        stamps.append(time.monotonic())

    await asyncio.gather(*[one() for _ in range(20)])
    stamps.sort()
    # in any 0.3s window there must be at most 5 starts
    for i in range(len(stamps)):
        in_window = [s for s in stamps if stamps[i] <= s < stamps[i] + 0.3 - 1e-3]
        assert len(in_window) <= 5


async def test_limiter_respects_tpm_and_reconcile():
    lim = RateLimiter(rpm=1000, tpm=100, window_s=0.2)
    ev = await lim.acquire(80)
    t0 = time.monotonic()
    lim.reconcile(ev, 10)       # real usage was smaller -> room frees up immediately
    await lim.acquire(80)
    assert time.monotonic() - t0 < 0.1
    t1 = time.monotonic()
    await lim.acquire(50)       # 90 used, must wait for the window to roll
    assert time.monotonic() - t1 >= 0.15


# ---------------------------------------------------------------- ledger
async def test_ledger_parallel_never_overspends_and_totals_exact():
    ledger = BudgetLedger(total_usd=1.0)
    reqs = [RequestBudget(cap_usd=None) for _ in range(200)]
    ok = 0

    async def spend(rb):
        nonlocal ok
        try:
            res = await ledger.reserve(0.01, rb)
        except BudgetExceeded:
            return
        await asyncio.sleep(0.001)
        await ledger.commit(res, 0.007, 10, 5, "s", "m")
        ok += 1

    await asyncio.gather(*[spend(r) for r in reqs])
    assert ledger.spent_usd <= 1.0 + 1e-9
    assert ledger.reserved_usd == pytest.approx(0.0, abs=1e-12)
    assert ledger.input_tokens == 10 * ok and ledger.output_tokens == 5 * ok
    assert sum(r.spent_usd for r in reqs) == pytest.approx(ledger.spent_usd)


async def test_ledger_request_cap():
    ledger = BudgetLedger(total_usd=None)
    rb = RequestBudget(cap_usd=0.02)
    await ledger.reserve(0.015, rb)
    with pytest.raises(BudgetExceeded) as ei:
        await ledger.reserve(0.01, rb)
    assert ei.value.scope == "request"


async def test_ledger_persists(tmp_path):
    p = tmp_path / "l.sqlite"
    l1 = BudgetLedger(total_usd=1.0, persist_path=p)
    rb = RequestBudget(cap_usd=None)
    r = await l1.reserve(0.5, rb)
    await l1.commit(r, 0.3, 1, 1, "s", "m")
    l2 = BudgetLedger(total_usd=1.0, persist_path=p)
    assert l2.spent_usd == pytest.approx(0.3)


# ---------------------------------------------------------------- router
class FakeCalls:
    """Scripted outcomes per model: list of exceptions or 'ok'; last entry repeats."""

    def __init__(self, script):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls = []

    async def __call__(self, http, cfg, req):
        self.calls.append(cfg.id)
        seq = self.script[cfg.id]
        outcome = seq.pop(0) if len(seq) > 1 else seq[0]
        if isinstance(outcome, BaseException):
            raise outcome
        if outcome == "slow":
            await asyncio.sleep(10)
        return '{"ok": true}', 100, 20


def router(models, script, total=10.0, **kw):
    fake = FakeCalls(script)
    r = LLMRouter({m.id: m for m in models}, BudgetLedger(total), policy=FAST, call=fake, **kw)
    return r, fake


async def test_router_retries_then_succeeds():
    r, fake = router([mk("a")], {"a": [ProviderError("500", 500), "ok"]})
    res = await r.chat("s", ["a"], REQ, RequestBudget(None))
    assert res.model_id == "a" and fake.calls == ["a", "a"]


async def test_router_falls_back_on_rate_limit_and_timeout():
    r, fake = router([mk("a"), mk("b"), mk("c", timeout_s=0.05)],
                     {"a": [RateLimitError("429", retry_after=100)], "b": [LLMTimeout("t")], "c": ["ok"]})
    rb = RequestBudget(None)
    res = await r.chat("s", ["a", "b", "c"], REQ, rb)
    assert res.model_id == "c"
    assert fake.calls[0] == "a" and fake.calls.count("a") == 1  # long Retry-After -> no wait
    assert fake.calls.count("b") == 1  # a timeout falls back at once when another model is left
    # timed-out calls are charged conservatively; the ok call is charged exactly
    assert rb.spent_usd > mk("c").cost(100, 20)


async def test_router_real_timeout_is_enforced():
    r, fake = router([mk("a", timeout_s=0.05), mk("b")], {"a": ["slow"], "b": ["ok"]})
    res = await r.chat("s", ["a", "b"], REQ, RequestBudget(None))
    assert res.model_id == "b"


async def test_router_bad_request_skips_without_retry():
    from app.llm.types import BadRequestError
    r, fake = router([mk("a"), mk("b")], {"a": [BadRequestError("400")], "b": ["ok"]})
    await r.chat("s", ["a", "b"], REQ, RequestBudget(None))
    assert fake.calls == ["a", "b"]


async def test_router_all_fail_kind():
    r, _ = router([mk("a"), mk("b")], {"a": [RateLimitError("429", 999)], "b": [RateLimitError("429", 999)]})
    with pytest.raises(AllModelsFailed) as ei:
        await r.chat("s", ["a", "b"], REQ, RequestBudget(None))
    assert ei.value.kind == "rate_limited"


async def test_router_circuit_breaker_opens():
    r, fake = router([mk("a"), mk("b")], {"a": [ProviderError("500", 500)], "b": ["ok"]},
                     breaker_failures=3, breaker_cooldown_s=60)
    await r.chat("s", ["a", "b"], REQ, RequestBudget(None))
    n = fake.calls.count("a")
    await r.chat("s", ["a", "b"], REQ, RequestBudget(None))
    assert fake.calls.count("a") == n  # breaker open: 'a' not even tried


async def test_rate_limit_bursts_do_not_open_the_breaker():
    # 429 = "slow down", not "broken": a burst of them must not lock a healthy model out.
    r, fake = router([mk("a")], {"a": [RateLimitError("429", retry_after=0.001)] * 5 + ["ok"]},
                     breaker_failures=3, breaker_cooldown_s=60)
    for _ in range(2):
        try:
            await r.chat("s", ["a"], REQ, RequestBudget(None))
        except AllModelsFailed:
            pass
    assert r.breakers["a"].allow()
    res = await r.chat("s", ["a"], REQ, RequestBudget(None))
    assert res.model_id == "a"


async def test_router_budget_falls_back_to_cheaper_then_fails_cleanly():
    pricey, cheap = mk("pricey", 1000, 1000), mk("cheap", 0.1, 0.1)
    r, fake = router([pricey, cheap], {"pricey": ["ok"], "cheap": ["ok"]})
    res = await r.chat("s", ["pricey", "cheap"], REQ, RequestBudget(cap_usd=0.01))
    assert res.model_id == "cheap" and "pricey" not in fake.calls
    with pytest.raises(BudgetExceeded):
        await r.chat("s", ["pricey"], REQ, RequestBudget(cap_usd=0.01))


async def test_router_missing_key_is_skipped(monkeypatch):
    monkeypatch.delenv("NOPE_KEY", raising=False)
    r, fake = router([mk("a", api_key_env="NOPE_KEY"), mk("b")], {"a": ["ok"], "b": ["ok"]})
    res = await r.chat("s", ["a", "b"], REQ, RequestBudget(None))
    assert res.model_id == "b" and fake.calls == ["b"]


async def test_router_parallel_totals_exact_and_cap_respected():
    m = mk("a", price_in=10, price_out=10)
    r, _ = router([m], {"a": ["ok"]}, total=0.05)
    rbs = [RequestBudget(None) for _ in range(50)]
    results = await asyncio.gather(*[r.chat("s", ["a"], REQ, rb) for rb in rbs], return_exceptions=True)
    ok = [x for x in results if not isinstance(x, BaseException)]
    assert r.ledger.spent_usd <= 0.05 + 1e-12
    assert r.ledger.spent_usd == pytest.approx(len(ok) * m.cost(100, 20))
    assert r.ledger.input_tokens == 100 * len(ok)
    assert all(isinstance(x, BudgetExceeded) for x in results if isinstance(x, BaseException))


async def test_cache_hit_costs_nothing():
    r, fake = router([mk("a")], {"a": ["ok"]}, cache=ResponseCache())
    await r.chat("s", ["a"], REQ, RequestBudget(None))
    rb = RequestBudget(None)
    res = await r.chat("s", ["a"], REQ, rb)
    assert res.cached and fake.calls == ["a"] and rb.spent_usd == 0 and rb.calls[0].cost_usd > 0


# ---------------------------------------------------------------- wire adapters
async def test_openai_adapter_wire_format_and_errors():
    seen = {}

    def handler(request: httpx.Request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = request.read()
        if seen.get("fail"):
            return httpx.Response(429, headers={"retry-after": "7"}, text="slow down")
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}],
                                         "usage": {"prompt_tokens": 11, "completion_tokens": 3}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cfg = mk("a", api_key_env="TEST_OAI_KEY")
    import os
    os.environ["TEST_OAI_KEY"] = "sk-test"
    assert await call_openai(client, cfg, REQ) == ("{}", 11, 3)
    assert seen["url"] == "http://fake/v1/chat/completions" and seen["auth"] == "Bearer sk-test"
    assert b'"response_format"' in seen["body"]
    seen["fail"] = True
    with pytest.raises(RateLimitError) as ei:
        await call_openai(client, cfg, REQ)
    assert ei.value.retry_after == 7


async def test_anthropic_adapter_wire_format():
    seen = {}

    def handler(request: httpx.Request):
        import json
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.read())
        seen["key"] = request.headers.get("x-api-key")
        return httpx.Response(200, json={"content": [{"type": "text", "text": "hi"}],
                                         "usage": {"input_tokens": 5, "output_tokens": 2}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cfg = ModelConfig(id="c", api="anthropic", base_url="https://api.anthropic.com", model="claude-x")
    req = ChatRequest(messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}])
    assert await call_anthropic(client, cfg, req) == ("hi", 5, 2)
    assert seen["url"] == "https://api.anthropic.com/v1/messages"
    assert seen["body"]["system"] == "sys" and seen["body"]["messages"] == [{"role": "user", "content": "q"}]


async def test_limiter_daily_cap_blocks_and_reports_remaining():
    lim = RateLimiter(rpm=1000, tpm=10**9, tpd=100, day_s=0.3)
    await lim.acquire(80)
    assert lim.day_remaining() == 20
    assert lim.estimated_wait(50) > 0.2      # would exceed the daily cap -> router falls back
    await asyncio.sleep(0.31)
    assert lim.day_remaining() == 100


async def test_daily_quota_429_is_detected_and_model_skipped_afterwards():
    from app.llm.types import DailyQuotaExceeded

    def handler(request):
        return httpx.Response(429, headers={"retry-after": "2520"},
                              text='{"error":{"message":"Rate limit reached on tokens per day (TPD)"}}')

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with pytest.raises(DailyQuotaExceeded):
        await call_openai(client, mk("a"), REQ)
    r, fake = router([mk("a"), mk("b")], {"a": [DailyQuotaExceeded("tpd", retry_after=2520)], "b": ["ok"]})
    await r.chat("s", ["a", "b"], REQ, RequestBudget(None))
    await r.chat("s", ["a", "b"], REQ, RequestBudget(None))
    assert fake.calls == ["a", "b", "b"]          # not retried, and skipped while its daily cap lasts
    with pytest.raises(AllModelsFailed) as ei:
        await r.chat("s", ["a"], REQ, RequestBudget(None))
    assert ei.value.kind == "quota_exhausted"


async def test_provider_json_rejection_retries_without_json_mode_and_charges_both_attempts():
    import json

    from app.llm.types import JSONGenerationError
    bodies = []
    rejected = "x" * 300   # Groq returns the output it rejected: ~100 tokens that may be billed

    def handler(request):
        body = json.loads(request.read())
        bodies.append(body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": {"message": "Failed to generate JSON.",
                                                       "code": "json_validate_failed", "failed_generation": rejected}})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"a": 1}'}}],
                                         "usage": {"prompt_tokens": 3, "completion_tokens": 2}})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    # the adapter reports the rejection (with the generated text's size) instead of retrying on its own
    with pytest.raises(JSONGenerationError) as ei:
        await call_openai(http, mk("a"), REQ)
    assert ei.value.generated_tokens == 100
    # the router retries without JSON mode, as a second attempt with its own reservation
    bodies.clear()
    ledger = BudgetLedger(1.0)
    router = LLMRouter({"a": mk("a")}, ledger, http=http, policy=RetryPolicy(base_delay_s=0.001))
    budget = RequestBudget(cap_usd=1.0)
    res = await router.chat("draft", ["a"], REQ, budget)
    assert res.text == '{"a": 1}' and len(bodies) == 2 and "response_format" not in bodies[1]
    first, second = budget.calls
    assert first.model_id == "a(json_failed)" and first.output_tokens == 100   # the rejected attempt is charged
    assert (second.input_tokens, second.output_tokens) == (3, 2)
    assert ledger.spent_usd == pytest.approx(first.cost_usd + second.cost_usd) and ledger.reserved_usd == 0


# ---------------------------------------------------------------- waiting for capacity
SHORT = RetryPolicy(max_attempts=1, base_delay_s=0.001, max_delay_s=0.01, max_queue_wait_s=0.05,
                    deadline_margin_s=0.05)


async def test_wait_estimate_counts_callers_already_queued():
    lim = RateLimiter(rpm=2, tpm=10**9, window_s=1.0)
    await lim.acquire(1)
    await lim.acquire(1)
    assert 0.9 < lim.estimated_wait(1) <= 1.0          # window full: next slot in ~1 s
    waiting = [asyncio.create_task(lim.acquire(1)) for _ in range(2)]
    await asyncio.sleep(0.01)
    assert 1.9 < lim.estimated_wait(1) <= 2.0          # two callers ahead take the 1 s slots
    for t in waiting:
        t.cancel()
    await asyncio.gather(*waiting, return_exceptions=True)
    assert 0.8 < lim.estimated_wait(1) <= 1.0          # cancelled callers leave the queue


async def test_busy_models_queue_until_the_deadline_instead_of_429():
    r, fake = router([mk("a", rpm=1), mk("b", rpm=1)], {"a": ["ok"], "b": ["ok"]}, limiter_window_s=0.4)
    r.policy = SHORT
    for m in ("a", "b"):                                 # both models used up for this window
        await r.chat("s", [m], REQ, RequestBudget(None))
    t0 = time.monotonic()
    res = await r.chat("s", ["a", "b"], REQ, RequestBudget(None, deadline=time.monotonic() + 2))
    assert res.model_id in ("a", "b") and 0.3 < time.monotonic() - t0 < 1.0


async def test_no_deadline_or_no_time_left_fails_fast_with_retry_after():
    r, _ = router([mk("a", rpm=1)], {"a": ["ok"]}, limiter_window_s=0.4)
    r.policy = SHORT
    await r.chat("s", ["a"], REQ, RequestBudget(None))
    for budget in (RequestBudget(None), RequestBudget(None, deadline=time.monotonic() + 0.2)):
        t0 = time.monotonic()
        with pytest.raises(AllModelsFailed) as e:
            await r.chat("s", ["a"], REQ, budget)
        assert e.value.kind == "rate_limited" and 0.2 < e.value.retry_after <= 0.4
        assert time.monotonic() - t0 < 0.2              # did not sit in the queue


async def test_ledger_waits_for_reservations_not_for_missing_money():
    ledger = BudgetLedger(1.0)
    holder = RequestBudget(None)
    held = await ledger.reserve(0.8, holder)                 # someone else's worst case is in flight
    waiter = RequestBudget(None, deadline=time.monotonic() + 2)
    task = asyncio.create_task(ledger.reserve(0.5, waiter))
    await asyncio.sleep(0.05)
    assert not task.done()                                   # money exists: waits instead of refusing
    await ledger.commit(held, 0.3, 10, 10, "s", "m")         # the call cost far less than its worst case
    res = await asyncio.wait_for(task, 1)
    assert res.amount == 0.5 and ledger.spent_usd + ledger.reserved_usd <= 1.0
    # without a deadline (eval/optimize) or when the money is really gone: refuse at once
    with pytest.raises(BudgetExceeded):
        await ledger.reserve(0.5, RequestBudget(None))
    await ledger.commit(res, 0.6, 1, 1, "s", "m")            # spent 0.9 of 1.0
    t0 = time.monotonic()
    with pytest.raises(BudgetExceeded):
        await ledger.reserve(0.2, RequestBudget(None, deadline=time.monotonic() + 5))
    assert time.monotonic() - t0 < 0.1


async def test_ledger_wait_gives_up_at_the_deadline():
    ledger = BudgetLedger(1.0)
    await ledger.reserve(0.9, RequestBudget(None))           # never settles
    t0 = time.monotonic()
    with pytest.raises(BudgetExceeded):
        await ledger.reserve(0.5, RequestBudget(None, deadline=time.monotonic() + 1.3))
    assert 0.2 < time.monotonic() - t0 < 0.6        # gives up 1 s before the deadline (a 402, not a 504)


async def test_limiter_serves_earliest_deadline_first():
    lim = RateLimiter(rpm=1, tpm=10**9, window_s=0.3)
    await lim.acquire(1)                                     # window full for 0.3 s
    order = []

    async def call(name, deadline):
        await lim.acquire(1, deadline)
        order.append(name)

    now = time.monotonic()
    late = asyncio.create_task(call("new request", now + 100))
    await asyncio.sleep(0.01)
    early = asyncio.create_task(call("request in progress", now + 10))
    await asyncio.sleep(0.01)
    assert lim.estimated_wait(1, now + 10) < lim.estimated_wait(1, now + 100)
    await asyncio.gather(late, early)
    assert order == ["request in progress", "new request"]   # arrived later, served first


async def test_budget_refusal_with_skipped_models_is_a_budget_error_not_upstream():
    # found against the live chaos server: one model's circuit open, the others refusing on budget
    # used to surface as AllModelsFailed (HTTP 502) instead of BudgetExceeded (HTTP 402)
    r, _ = router([mk("down"), mk("pricey", price_in=1e6, price_out=1e6)],
                  {"down": [ProviderError("503", 503)], "pricey": ["ok"]}, breaker_failures=1)
    with pytest.raises(AllModelsFailed):
        await r.chat("s", ["down"], REQ, RequestBudget(None))        # opens "down"'s breaker
    with pytest.raises(BudgetExceeded):
        await r.chat("s", ["down", "pricey"], REQ, RequestBudget(cap_usd=1e-6))



async def test_timeout_is_retried_only_when_no_other_model_is_left():
    r, fake = router([mk("only")], {"only": [LLMTimeout("t"), LLMTimeout("t"), "ok"]})
    res = await r.chat("s", ["only"], REQ, RequestBudget(None))
    assert res.model_id == "only" and fake.calls == ["only"] * 3       # single-model setup: keeps retrying
    r, fake = router([mk("a"), mk("b")], {"a": [LLMTimeout("t")], "b": ["ok"]})
    assert (await r.chat("s", ["a", "b"], REQ, RequestBudget(None))).model_id == "b"
    assert fake.calls == ["a", "b"]                                      # one timeout, then the fallback


async def test_model_whose_context_window_is_too_small_is_skipped_before_any_spend():
    called = []

    async def call(http, cfg, req):
        called.append(cfg.id)
        return "{}", 10, 5

    small, big = mk("small", context_window=150), mk("big")        # REQ needs ~124 input + 100 output tokens
    ledger = BudgetLedger(1.0)
    router = LLMRouter({"small": small, "big": big}, ledger, call=call)
    res = await router.chat("draft", ["small", "big"], REQ, RequestBudget(cap_usd=1.0))
    assert res.model_id == "big" and called == ["big"]                # small was never sent a cut-off prompt
    assert not router.breakers["small"].consecutive                   # and is not counted as a failure
    with pytest.raises(AllModelsFailed) as ei:
        await router.chat("draft", ["small"], REQ, RequestBudget(cap_usd=1.0))
    assert "context_window is 150" in ei.value.public_summary()        # the client is told why
    assert called == ["big"] and ledger.reserved_usd == 0
