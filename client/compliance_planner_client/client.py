"""Sync and async clients with retries.

Retried (exponential backoff with jitter, honouring Retry-After): 429, 502, 503, connection errors.
Not retried: 400/422 (fix the request), 402 (budget), 504 (the work already took the full server timeout;
retrying would double the cost - the caller decides), 500 (likely a bug).
"""
from __future__ import annotations

import asyncio
import json
import random
import time
import uuid

import httpx

from compliance_planner_client.errors import (
    BudgetExceededError,
    ConnectionError,
    InvalidRequestError,
    PlannerError,
    RateLimitedError,
    ServerError,
    TimeoutError,
)
from compliance_planner_client.models import PlanRequest, PlanResponse

RETRY_STATUSES = {429, 502, 503}
DEFAULT_TIMEOUT = 200.0  # server-side request timeout is 180 s by default


def _cost(resp: httpx.Response) -> float | None:
    try:
        return float(resp.headers["x-cost-usd"])
    except (KeyError, ValueError):
        return None


def _error_from(resp: httpx.Response) -> PlannerError:
    err = _typed_error(resp)
    err.request_id, err.cost_usd = resp.headers.get("x-request-id"), _cost(resp)
    return err


def _typed_error(resp: httpx.Response) -> PlannerError:
    try:
        err = resp.json().get("error", {})
        etype, msg = err.get("type"), err.get("message") or resp.text
    except ValueError:
        etype, msg = None, resp.text or f"HTTP {resp.status_code}"
    s = resp.status_code
    if s == 400 or s == 422:
        return InvalidRequestError(msg, s, etype)
    if s == 402:
        return BudgetExceededError(msg, s, etype)
    if s == 429:
        ra = resp.headers.get("retry-after")
        return RateLimitedError(msg, s, etype, retry_after=float(ra) if ra and ra.replace(".", "").isdigit() else None)
    if s == 504:
        return TimeoutError(msg, s, etype)
    return ServerError(msg, s, etype)


def _delay(attempt: int, err: Exception | None, base: float, cap: float) -> float:
    if isinstance(err, RateLimitedError) and err.retry_after is not None:
        return min(cap, err.retry_after)
    return random.uniform(0, min(cap, base * 2 ** attempt))


def _retryable(err: Exception) -> bool:
    return isinstance(err, (RateLimitedError, ConnectionError)) or \
        (isinstance(err, ServerError) and err.status in RETRY_STATUSES)


class _Base:
    def __init__(self, base_url: str, timeout: float, max_retries: int, backoff_base: float,
                 backoff_cap: float, headers: dict | None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.backoff_cap = backoff_cap
        self.headers = headers or {}

    @staticmethod
    def _body(scenario: str | PlanRequest, max_cost_usd: float | None) -> dict:
        req = scenario if isinstance(scenario, PlanRequest) else \
            PlanRequest(scenario=scenario, max_cost_usd=max_cost_usd)
        return req.model_dump(exclude_none=True)

    @staticmethod
    def _parse(resp: httpx.Response) -> PlanResponse:
        if resp.status_code != 200:
            raise _error_from(resp)
        out = PlanResponse.model_validate(resp.json())
        out.request_id = resp.headers.get("x-request-id")
        out.as_of_date = resp.headers.get("x-as-of-date")
        try:
            out.verification = json.loads(resp.headers["x-verification"])
        except (KeyError, ValueError):
            out.verification = None
        return out


class PlannerClient(_Base):
    """Synchronous client.

    >>> with PlannerClient("http://localhost:8000") as c:
    ...     r = c.plan("A broker wants to ...", max_cost_usd=0.05)
    ...     print(r.plan[0].citations[0].document)
    """

    def __init__(self, base_url: str = "http://localhost:8000", timeout: float = DEFAULT_TIMEOUT,
                 max_retries: int = 3, backoff_base: float = 1.0, backoff_cap: float = 30.0,
                 headers: dict | None = None, transport: httpx.BaseTransport | None = None):
        super().__init__(base_url, timeout, max_retries, backoff_base, backoff_cap, headers)
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout, headers=self.headers, transport=transport)

    def plan(self, scenario: str | PlanRequest, max_cost_usd: float | None = None,
             request_id: str | None = None) -> PlanResponse:
        """request_id is sent as X-Request-ID on every attempt (generated if omitted), so the server's
        logs tie a call's retries together."""
        body = self._body(scenario, max_cost_usd)
        headers = {"X-Request-ID": request_id or uuid.uuid4().hex[:16]}
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._http.post("/v1/plan", json=body, headers=headers)
                return self._parse(resp)
            except httpx.TimeoutException as e:
                raise TimeoutError(f"no response within {self.timeout}s") from e
            except httpx.TransportError as e:
                last = ConnectionError(f"cannot reach {self.base_url}: {e}")
            except PlannerError as e:
                last = e
            if not _retryable(last) or attempt == self.max_retries:
                raise last
            time.sleep(_delay(attempt, last, self.backoff_base, self.backoff_cap))
        raise last  # pragma: no cover

    def health(self) -> dict:
        return self._http.get("/health").json()

    def close(self) -> None:
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class AsyncPlannerClient(_Base):
    """Asynchronous client; same behaviour as PlannerClient.

    >>> async with AsyncPlannerClient("http://localhost:8000") as c:
    ...     results = await asyncio.gather(*(c.plan(s) for s in scenarios))
    """

    def __init__(self, base_url: str = "http://localhost:8000", timeout: float = DEFAULT_TIMEOUT,
                 max_retries: int = 3, backoff_base: float = 1.0, backoff_cap: float = 30.0,
                 headers: dict | None = None, transport: httpx.AsyncBaseTransport | None = None,
                 max_connections: int = 50):
        super().__init__(base_url, timeout, max_retries, backoff_base, backoff_cap, headers)
        self._http = httpx.AsyncClient(base_url=self.base_url, timeout=timeout, headers=self.headers,
                                       transport=transport, limits=httpx.Limits(max_connections=max_connections))

    async def plan(self, scenario: str | PlanRequest, max_cost_usd: float | None = None,
             request_id: str | None = None) -> PlanResponse:
        """request_id is sent as X-Request-ID on every attempt (generated if omitted), so the server's
        logs tie a call's retries together."""
        body = self._body(scenario, max_cost_usd)
        headers = {"X-Request-ID": request_id or uuid.uuid4().hex[:16]}
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = await self._http.post("/v1/plan", json=body, headers=headers)
                return self._parse(resp)
            except httpx.TimeoutException as e:
                raise TimeoutError(f"no response within {self.timeout}s") from e
            except httpx.TransportError as e:
                last = ConnectionError(f"cannot reach {self.base_url}: {e}")
            except PlannerError as e:
                last = e
            if not _retryable(last) or attempt == self.max_retries:
                raise last
            await asyncio.sleep(_delay(attempt, last, self.backoff_base, self.backoff_cap))
        raise last  # pragma: no cover

    async def health(self) -> dict:
        return (await self._http.get("/health")).json()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.aclose()
