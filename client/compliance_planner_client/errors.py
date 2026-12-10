"""Typed exceptions. Catch PlannerError for all of them."""
from __future__ import annotations


class PlannerError(Exception):
    """request_id and cost_usd come from the server's X-Request-ID / X-Cost-USD headers (None when the
    service was not reached): a failed request may still have spent money on model calls."""

    def __init__(self, message: str, status: int | None = None, error_type: str | None = None):
        super().__init__(message)
        self.message = message
        self.status = status
        self.error_type = error_type
        self.request_id: str | None = None
        self.cost_usd: float | None = None


class InvalidRequestError(PlannerError):
    """422 (or 400) invalid_request - the request was rejected (e.g. scenario too short). Not retried."""


class BudgetExceededError(PlannerError):
    """402 - the per-request cap or the server's total budget would be exceeded. Not retried."""


class RateLimitedError(PlannerError):
    """429 - every model is rate-limited. Retried with backoff; raised when retries run out."""

    def __init__(self, message: str, status: int | None = 429, error_type: str | None = None,
                 retry_after: float | None = None):
        super().__init__(message, status, error_type)
        self.retry_after = retry_after


class TimeoutError(PlannerError):  # noqa: A001 - deliberate, namespaced in this package
    """504 upstream_timeout from the server, or the client's own timeout expired."""


class ServerError(PlannerError):
    """5xx - 502 upstream_error, 503 service_unavailable, 500 internal_error."""


class ConnectionError(PlannerError):  # noqa: A001
    """Could not reach the service."""
