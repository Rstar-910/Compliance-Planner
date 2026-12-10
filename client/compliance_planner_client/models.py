"""Typed request/response objects mirroring the service's JSON."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Model(BaseModel):
    model_config = ConfigDict(extra="allow")  # forward compatible: new server fields don't break clients


class PlanRequest(_Model):
    scenario: str = Field(min_length=10, max_length=5000)   # same limits as the server (after trimming)
    max_cost_usd: float | None = Field(default=None, gt=0)

    @field_validator("scenario", mode="before")
    @classmethod
    def _trim(cls, v):
        return v.strip() if isinstance(v, str) else v


class Citation(_Model):
    document: str
    page: int
    quote: str


class PlanStep(_Model):
    step: str
    why: str
    citations: list[Citation]


class NotAllowed(_Model):
    what: str
    alternative: str
    citations: list[Citation]


class OpenQuestion(_Model):
    question: str
    why_unclear: str


class ModelUse(_Model):
    step: str
    model: str


class Usage(_Model):
    cost_usd: float
    input_tokens: int
    output_tokens: int
    latency_ms: float
    models: list[ModelUse] = []
    as_of_date: str | None = None   # the date whose rules in force were applied (AS_OF_DATE)


class PlanResponse(_Model):
    plan: list[PlanStep]
    not_allowed: list[NotAllowed]
    open_questions: list[OpenQuestion]
    usage: Usage
    request_id: str | None = None   # from the X-Request-ID response header (quote it when reporting issues)
