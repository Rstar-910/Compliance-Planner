"""The single entry point for model calls: rate limits, budget, retries, timeouts, fallback.

    router.chat(step, chain, request, request_budget) -> ChatResult

For each model in the chain (primary first, then fallbacks):
  - skip it if its circuit breaker is open or its API key is missing;
  - reserve the worst-case cost (BudgetExceeded -> try the next, presumably cheaper, model);
  - wait for a rate-limit slot: up to max_queue_wait_s on each model in order, so a busy preferred
    model falls back to the next one quickly;
  - call with a timeout; retry transient errors with exponential backoff + full jitter,
    honouring Retry-After; non-retryable errors (400/401) go straight to the next model.
    A timeout moves on to the next usable model at once (a model that just ran out of time on a
    request usually does again: three 145 s timeouts in a row made one answer take 927 s); it is
    retried only when no other model is left in the chain.
If every usable model is only busy (rate-limited) and the request has a deadline, queue on the
model whose queue frees up first, as long as that is before the deadline (minus a margin). Only
if no wait fits does the request fail as rate_limited, with the expected wait as retry_after.
If every model fails, raise AllModelsFailed whose `.kind` drives the HTTP status.
"""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import random
import time
from dataclasses import dataclass

import httpx

from app.config import ModelConfig
from app.llm.budget import BudgetLedger, RequestBudget
from app.llm.providers import call_model
from app.llm.ratelimit import RateLimiter
from app.llm.types import (
    AllModelsFailed,
    BudgetExceeded,
    ChatRequest,
    ChatResult,
    ContextTooSmall,
    DailyQuotaExceeded,
    JSONGenerationError,
    LLMError,
    LLMTimeout,
    ModelUnavailable,
    RateLimitError,
)

log = logging.getLogger("router")


class CircuitOpen(LLMError):
    kind = "circuit_open"


class QueueTimeout(LLMError):
    kind = "rate_limited"


class CircuitBreaker:
    def __init__(self, failures: int, cooldown_s: float):
        self.threshold = failures
        self.cooldown_s = cooldown_s
        self.consecutive = 0
        self.open_until = 0.0

    def allow(self) -> bool:
        # After the cooldown we let calls through again ("half-open"); one more failure re-opens.
        return time.monotonic() >= self.open_until

    def success(self) -> None:
        self.consecutive = 0

    def failure(self) -> None:
        self.consecutive += 1
        if self.consecutive >= self.threshold:
            self.open_until = time.monotonic() + self.cooldown_s
            self.consecutive = self.threshold - 1  # half-open: next failure re-opens immediately


@dataclass
class RetryPolicy:
    max_attempts: int = 3
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0
    max_retry_after_s: float = 20.0   # a longer Retry-After -> fall back instead of waiting
    max_queue_wait_s: float = 30.0    # longer wait for a rate-limit slot -> fall back
    deadline_margin_s: float = 10.0   # when queueing to the deadline, leave this long for the call

    def backoff(self, attempt: int) -> float:
        return random.uniform(0, min(self.max_delay_s, self.base_delay_s * 2 ** attempt))


class ResponseCache:
    """In-memory cache keyed by (model, request). Used by optimize/eval so combinations that
    share an upstream step don't pay for it twice. Optional file persistence."""

    def __init__(self, path=None):
        self.path = path
        self._data: dict[str, dict] = {}
        if path is not None and path.exists():
            for line in path.read_text().splitlines():
                rec = json.loads(line)
                self._data[rec["k"]] = rec["v"]

    @staticmethod
    def key(cfg: ModelConfig, req: ChatRequest) -> str:
        blob = json.dumps([cfg.api, cfg.base_url, cfg.model, req.messages, req.max_tokens,
                           req.json_mode, req.temperature], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def get(self, k: str) -> dict | None:
        return self._data.get(k)

    def put(self, k: str, v: dict) -> None:
        self._data[k] = v
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a") as f:
                f.write(json.dumps({"k": k, "v": v}) + "\n")


class LLMRouter:
    def __init__(self, models: dict[str, ModelConfig], ledger: BudgetLedger,
                 http: httpx.AsyncClient | None = None, policy: RetryPolicy | None = None,
                 breaker_failures: int = 5, breaker_cooldown_s: float = 30.0,
                 cache: ResponseCache | None = None, call=call_model, limiter_window_s: float = 60.0):
        self.models = models
        self.ledger = ledger
        self.http = http or httpx.AsyncClient(limits=httpx.Limits(max_connections=200))
        self.policy = policy or RetryPolicy()
        self.cache = cache
        self._call = call  # injectable for tests / fault injection
        self.limiters = {m.id: RateLimiter(m.limits.requests_per_minute, m.limits.tokens_per_minute,
                                           window_s=limiter_window_s, tpd=m.limits.tokens_per_day)
                         for m in models.values()}
        self.breakers = {m.id: CircuitBreaker(breaker_failures, breaker_cooldown_s) for m in models.values()}
        self.sems = {m.id: asyncio.Semaphore(m.limits.max_concurrency) for m in models.values()
                     if m.limits.max_concurrency}

    async def aclose(self) -> None:
        await self.http.aclose()

    async def chat(self, step: str, chain: list[str], req: ChatRequest, budget: RequestBudget) -> ChatResult:
        errors: list[tuple[str, BaseException]] = []
        attempts: list[str] = []
        busy: list[ModelConfig] = []      # models that had no rate-limit slot within max_queue_wait_s

        def usable(m: str) -> bool:
            c = self.models.get(m)
            return c is not None and c.available and self.breakers[m].allow()

        async def attempt(cfg: ModelConfig, max_wait: float, fallback_left: bool = False) -> ChatResult | None:
            try:
                result = await self._try_model(step, cfg, req, budget, attempts, max_wait, fallback_left)
                result.attempts = attempts
                return result
            except BudgetExceeded as e:
                attempts.append(f"{cfg.id}:budget")
                errors.append((cfg.id, e))
            except LLMError as e:
                attempts.append(f"{cfg.id}:{e.kind}")
                errors.append((cfg.id, e))
                if isinstance(e, QueueTimeout):
                    busy.append(cfg)
                log.warning("step=%s model=%s failed: %s", step, cfg.id, e)
            return None

        for k, model_id in enumerate(chain):
            cfg = self.models.get(model_id)
            fallback_left = any(usable(m) for m in chain[k + 1:] if m != model_id)
            if cfg is not None and (result := await attempt(cfg, self.policy.max_queue_wait_s, fallback_left)):
                return result

        # Every model was busy or failed. Queue on the busy model that frees up first, if it would
        # start before the request's deadline; otherwise fail now as rate_limited (HTTP 429).
        retry_after = None
        if busy:
            waits = {c.id: self.limiters[c.id].estimated_wait(self._tokens(c, req), budget.deadline) for c in busy}
            cfg = min(busy, key=lambda c: waits[c.id])
            retry_after = waits[cfg.id]
            if budget.deadline is not None and self.breakers[cfg.id].allow():
                left = budget.deadline - time.monotonic() - self.policy.deadline_margin_s
                if waits[cfg.id] < left and (result := await attempt(cfg, left)):
                    return result

        # Models skipped without a call (circuit open, no API key) were never tried. If every model
        # that was tried refused on budget, this is a budget error (402), not an upstream one (502).
        tried = [e for _, e in errors if not isinstance(e, (CircuitOpen, ModelUnavailable))]
        if tried and all(isinstance(e, BudgetExceeded) for e in tried):
            # Surface the clearest budget error (smallest shortfall) to the caller.
            raise min(tried, key=lambda e: e.needed - e.remaining)
        raise AllModelsFailed(step, errors, retry_after=retry_after)

    @staticmethod
    def _tokens(cfg: ModelConfig, req: ChatRequest) -> int:
        """Tokens a call reserves in the rate limiter: estimated input + its output cap."""
        return req.estimate_input_tokens() + min(req.max_tokens, cfg.max_output_tokens)

    async def _try_model(self, step: str, cfg: ModelConfig, req: ChatRequest,
                         budget: RequestBudget, attempts: list[str], max_wait: float,
                         fallback_left: bool = False) -> ChatResult:
        if not cfg.available:
            raise ModelUnavailable(f"{cfg.id}: env var {cfg.api_key_env} not set")
        if not self.breakers[cfg.id].allow():
            raise CircuitOpen(f"{cfg.id}: circuit open after repeated failures")

        max_out = min(req.max_tokens, cfg.max_output_tokens)
        est_in = req.estimate_input_tokens()
        if cfg.context_window and est_in + max_out > cfg.context_window:
            # A provider would cut such a prompt silently (or reject it): use another model instead.
            raise ContextTooSmall(f"{cfg.id}: request needs ~{est_in + max_out:,} tokens (input estimate + output "
                                  f"cap) but its context_window is {cfg.context_window:,}")

        if self.cache is not None:
            k = ResponseCache.key(cfg, req)
            hit = self.cache.get(k)
            if hit:
                cost = cfg.cost(hit["in"], hit["out"])
                await self.ledger.record_cached(budget, step, cfg.id, hit["in"], hit["out"], cost, hit.get("ms", 0.0))
                return ChatResult(hit["text"], hit["in"], hit["out"], cfg.id, cost, hit.get("ms", 0.0), cached=True)

        last: LLMError | None = None
        send = req   # what is sent; differs from req only after a provider JSON-mode rejection
        for attempt in range(self.policy.max_attempts):
            worst_case = cfg.cost(est_in, max_out)
            reservation = await self.ledger.reserve(worst_case, budget)  # may raise BudgetExceeded
            billed = False
            sent = False
            try:
                limiter = self.limiters[cfg.id]
                if limiter.daily_blocked(est_in + max_out):
                    raise DailyQuotaExceeded(f"{cfg.id}: daily token quota exhausted")
                if limiter.estimated_wait(est_in + max_out, budget.deadline) > max_wait:
                    # e.g. a long queue or a long Retry-After pause: try another model instead.
                    raise QueueTimeout(f"{cfg.id}: no rate-limit slot within {max_wait:.0f}s")
                try:
                    ev = await asyncio.wait_for(limiter.acquire(est_in + max_out, budget.deadline), max_wait)
                except TimeoutError:
                    raise QueueTimeout(f"{cfg.id}: no rate-limit slot within {max_wait:.0f}s") from None
                t0 = time.perf_counter()
                sent = True
                try:
                    sem = self.sems.get(cfg.id)
                    if sem:
                        async with sem:
                            text, in_tok, out_tok = await asyncio.wait_for(
                                self._call(self.http, cfg, send), cfg.timeout_s * 1.2 + 0.5)
                    else:
                        text, in_tok, out_tok = await asyncio.wait_for(
                            self._call(self.http, cfg, send), cfg.timeout_s * 1.2 + 0.5)
                except TimeoutError:
                    raise LLMTimeout(f"{cfg.id}: timed out after {cfg.timeout_s}s") from None
                latency_ms = (time.perf_counter() - t0) * 1000
                limiter.reconcile(ev, in_tok + out_tok)
                cost = cfg.cost(in_tok, out_tok)
                await self.ledger.commit(reservation, cost, in_tok, out_tok, step, cfg.id, latency_ms)
                billed = True
                self.breakers[cfg.id].success()
                attempts.append(f"{cfg.id}:ok")
                if self.cache is not None:
                    self.cache.put(ResponseCache.key(cfg, req),
                                   {"text": text, "in": in_tok, "out": out_tok, "ms": latency_ms})
                return ChatResult(text, in_tok, out_tok, cfg.id, cost, latency_ms)
            except asyncio.CancelledError:
                # Request cancelled (e.g. request timeout) while a call was in flight: the provider
                # may still bill it, so charge the reservation rather than release it.
                if sent and not billed:
                    await self.ledger.commit(reservation, worst_case, est_in, 0, step, cfg.id + "(cancelled)")
                    billed = True
                raise
            except JSONGenerationError as e:
                # The provider rejected the model's output in JSON mode (seen on Groq). The attempt may be
                # billed: charge its input and the text it generated. Then ask again without JSON mode (our
                # parser and repair step handle the output), as a new attempt with its own reservation.
                limiter.reconcile(ev, est_in + e.generated_tokens)
                await self.ledger.commit(reservation, cfg.cost(est_in, e.generated_tokens), est_in,
                                         e.generated_tokens, step, cfg.id + "(json_failed)")
                billed = True
                last = e
                if send.json_mode:
                    send = dataclasses.replace(send, json_mode=False)
                    attempts.append(f"{cfg.id}:json_failed")
                    continue
            except LLMTimeout as e:
                # The provider may still bill a call we gave up on: charge the reservation.
                await self.ledger.commit(reservation, worst_case, est_in, 0, step, cfg.id + "(timeout)")
                billed = True
                last = e
            except (QueueTimeout, DailyQuotaExceeded) as e:
                if isinstance(e, DailyQuotaExceeded) and not sent:
                    raise  # our own pre-check: nothing was sent
                if isinstance(e, QueueTimeout):
                    raise  # don't retry the same saturated model; fall back now
                last = e
            except LLMError as e:
                last = e
            finally:
                if not billed:
                    await self.ledger.release(reservation)

            # A 429 means "slow down", not "broken": the limiter pause below handles it. Counting it
            # toward the breaker made a burst of 429s lock a healthy model out for the cooldown.
            if not (isinstance(last, RateLimitError) and last.retryable):
                self.breakers[cfg.id].failure()
            attempts.append(f"{cfg.id}:{last.kind}")
            if isinstance(last, RateLimitError) and not last.retryable and last.retry_after:
                self.limiters[cfg.id].pause(last.retry_after, "daily")   # daily cap: skip meanwhile
            if not last.retryable or attempt == self.policy.max_attempts - 1:
                break
            if isinstance(last, LLMTimeout) and fallback_left:
                break   # don't spend another full timeout here: the next model is likely faster
            delay = self.policy.backoff(attempt)
            if isinstance(last, RateLimitError):
                ra = last.retry_after
                if ra is not None:
                    self.limiters[cfg.id].pause(ra)
                    if ra > self.policy.max_retry_after_s:
                        break  # too long to wait: fall back to the next model
                    delay = max(delay, ra)
                else:
                    self.limiters[cfg.id].pause(delay)
            if not self.breakers[cfg.id].allow():
                break
            await asyncio.sleep(delay)
        assert last is not None
        raise last
