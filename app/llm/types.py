"""Shared request/response types and the error hierarchy for the LLM layer."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ChatRequest:
    messages: list[dict]          # [{"role": "system"|"user"|"assistant", "content": str}]
    max_tokens: int = 2048
    json_mode: bool = True
    temperature: float | None = None  # None -> model config default

    def estimate_input_tokens(self) -> int:
        # Conservative (over-)estimate: ~3 chars per token plus per-message overhead.
        # Over-estimating means budget reservations are never too small.
        chars = sum(len(m["content"]) for m in self.messages)
        return int(chars / 3) + 8 * len(self.messages) + 16


@dataclass
class ChatResult:
    text: str
    input_tokens: int
    output_tokens: int
    model_id: str
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    cached: bool = False
    attempts: list[str] = field(default_factory=list)  # e.g. ["m1:rate_limited", "m2:ok"]


class LLMError(Exception):
    """Base class. `retryable` errors are retried on the same model, then fall back."""
    retryable = False
    kind = "upstream_error"


class RateLimitError(LLMError):
    retryable = True
    kind = "rate_limited"

    def __init__(self, msg: str, retry_after: float | None = None):
        super().__init__(msg)
        self.retry_after = retry_after


class DailyQuotaExceeded(RateLimitError):
    """429 caused by a per-DAY cap (free tiers). Retrying soon won't help: fall back, or stop a
    measurement run and resume later."""
    retryable = False
    kind = "quota_exhausted"


class ProviderError(LLMError):
    """5xx, overloaded, connection reset, malformed response..."""
    retryable = True
    kind = "upstream_error"

    def __init__(self, msg: str, status: int | None = None):
        super().__init__(msg)
        self.status = status


class LLMTimeout(LLMError):
    retryable = True
    kind = "timeout"


class BadRequestError(LLMError):
    """4xx other than 429 - retrying the same model won't help; try the next one."""
    kind = "bad_request"


class JSONGenerationError(BadRequestError):
    """The provider itself rejected the model's output as invalid JSON (JSON mode). The router charges the
    attempt (the provider may bill it) and asks again without JSON mode, as a new attempt."""
    kind = "json_failed"

    def __init__(self, msg: str, generated_tokens: int = 0):
        super().__init__(msg)
        self.generated_tokens = generated_tokens   # estimated from the rejected output, if the provider sent it


class AuthError(BadRequestError):
    kind = "auth_error"


class ModelUnavailable(LLMError):
    kind = "unavailable"


class ContextTooSmall(LLMError):
    """The request would not fit the model's context_window: skip the model rather than send a prompt it
    would cut off."""
    kind = "context_too_small"


class BudgetExceeded(Exception):
    def __init__(self, scope: str, needed: float, remaining: float):
        self.scope = scope  # "request" or "total"
        self.needed = needed
        self.remaining = remaining
        super().__init__(
            f"{scope} budget would be exceeded: next call may cost up to ${needed:.5f}, "
            f"only ${max(remaining, 0):.5f} remains"
        )


class AllModelsFailed(Exception):
    """Every model in a step's chain failed. `kind` summarises why (for HTTP mapping)."""

    def __init__(self, step: str, errors: list[tuple[str, BaseException]], retry_after: float | None = None):
        self.step = step
        self.errors = errors
        self.retry_after = retry_after   # seconds until a model would have capacity (rate_limited)
        kinds = {getattr(e, "kind", "budget" if isinstance(e, BudgetExceeded) else "error") for _, e in errors}
        if "quota_exhausted" in kinds and kinds <= {"quota_exhausted", "rate_limited", "unavailable", "circuit_open"}:
            self.kind = "quota_exhausted"
        elif "budget" in kinds and kinds <= {"budget", "unavailable", "circuit_open"}:
            self.kind = "budget_exceeded"   # every model actually tried refused on budget
        elif kinds and kinds <= {"unavailable"}:
            self.kind = "no_model"   # no usable model at all (e.g. every API key missing)
        elif kinds and kinds <= {"rate_limited", "unavailable", "circuit_open"}:
            self.kind = "rate_limited" if "rate_limited" in kinds else "upstream_error"
        elif kinds and kinds <= {"timeout", "unavailable", "circuit_open"}:
            self.kind = "upstream_timeout" if "timeout" in kinds else "upstream_error"
        else:
            self.kind = "upstream_error"
        detail = "; ".join(f"{m}: {type(e).__name__}: {e}" for m, e in errors[-6:])
        super().__init__(f"all models failed for step '{step}' ({detail})")

    def public_summary(self) -> str:
        """What a client may see: model ids, failure kinds and HTTP statuses, never provider text.
        (Provider responses can echo request details; the full detail goes to the redacted log.)"""
        parts = []
        for m, e in self.errors[-6:]:
            if isinstance(e, (ModelUnavailable, ContextTooSmall)):
                parts.append(str(e))                     # our own text (names and sizes), never provider text
            else:
                status = getattr(e, "status", None)
                parts.append(f"{m}: {getattr(e, 'kind', type(e).__name__)}" + (f" (HTTP {status})" if status else ""))
        return f"all models failed for step '{self.step}': " + "; ".join(parts)
