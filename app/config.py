"""Configuration: model registry (models.yaml), pipeline settings, selected models, env vars.

Everything that changes between deployments lives in YAML or environment variables, so
adding or swapping a model never needs a code change.
"""
from __future__ import annotations

import os
import re
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

ROOT = Path(os.environ.get("APP_ROOT") or Path(__file__).resolve().parent.parent)

_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?\}")


def _expand_env(value):
    """Expand ${VAR} / ${VAR:-default} inside YAML strings (e.g. an Ollama host for Docker)."""
    if isinstance(value, str):
        return _ENV_PATTERN.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), value)
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    return value


def llm_timeout_s() -> float:
    return float(os.environ.get("LLM_TIMEOUT_S", "60"))


class Price(BaseModel):
    input: float = 0.0   # USD per million input tokens
    output: float = 0.0  # USD per million output tokens


class Limits(BaseModel):
    requests_per_minute: int = 60
    tokens_per_minute: int = 100_000
    max_concurrency: int | None = None  # optional cap on in-flight calls (useful for local models)
    tokens_per_day: int | None = None   # optional daily token cap (free tiers); counted from process start


class ModelConfig(BaseModel):
    id: str
    api: Literal["openai", "anthropic"]
    base_url: str
    api_key_env: str | None = None
    model: str
    price_per_million_tokens: Price = Field(default_factory=Price)
    limits: Limits = Field(default_factory=Limits)
    # Optional knobs (all have safe defaults):
    timeout_s: float = Field(default_factory=llm_timeout_s)   # default: LLM_TIMEOUT_S (60)
    max_output_tokens: int = 4096
    json_mode: bool = True                 # send response_format=json_object (OpenAI API only)
    max_tokens_param: str = "max_tokens"   # some OpenAI models want "max_completion_tokens"
    temperature: float | None = 0.0
    extra_body: dict = Field(default_factory=dict)  # merged into the request body
    # Model family, so the judge never grades answers written by its own family (self-preference).
    # Defaults to the vendor prefix of `model` ("nvidia/nemotron-..." -> "nvidia").
    family: str | None = None
    judge_only: bool = False   # used only as an eval judge: never a pipeline candidate or fallback

    @property
    def family_name(self) -> str:
        if self.family:
            return self.family
        return (self.model.split("/")[0] if "/" in self.model else self.model.split("-")[0]).lower()

    @property
    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env) if self.api_key_env else None

    @property
    def available(self) -> bool:
        """A model whose key env var is configured but unset is skipped, not fatal."""
        return self.api_key_env is None or bool(self.api_key)

    def cost(self, input_tokens: float, output_tokens: float) -> float:
        p = self.price_per_million_tokens
        return (input_tokens * p.input + output_tokens * p.output) / 1_000_000


class StepSelection(BaseModel):
    model: str
    fallbacks: list[str] = Field(default_factory=list)

    @property
    def chain(self) -> list[str]:
        return [self.model] + [m for m in self.fallbacks if m != self.model]


class Settings(BaseModel):
    models_path: Path
    selected_path: Path
    pipeline_path: Path
    docs_dir: Path
    index_dir: Path
    ledger_path: Path
    total_budget_usd: float
    per_request_cap_usd: float
    request_timeout_s: float
    max_retries: int          # retries per model after the first attempt (then fall back)
    llm_timeout_s: float      # per-call timeout for models without their own timeout_s
    as_of_date: date          # rules "in force" are judged as of this date
    max_queue_wait_s: float
    breaker_failures: int
    breaker_cooldown_s: float


def _path(env: str, default: str) -> Path:
    p = Path(os.environ.get(env, default))
    return p if p.is_absolute() else ROOT / p


def load_settings() -> Settings:
    return Settings(
        models_path=_path("MODELS_CONFIG", "config/models.yaml"),
        selected_path=_path("SELECTED_CONFIG", "config/selected.yaml"),
        pipeline_path=_path("PIPELINE_CONFIG", "config/pipeline.yaml"),
        docs_dir=_path("DOCS_DIR", "documents"),
        index_dir=_path("INDEX_DIR", "data/index"),
        ledger_path=_path("LEDGER_PATH", "data/ledger.sqlite"),
        total_budget_usd=float(os.environ.get("TOTAL_BUDGET_USD", "5.00")),
        per_request_cap_usd=float(os.environ.get("PER_REQUEST_CAP_USD", "0.05")),
        request_timeout_s=float(os.environ.get("REQUEST_TIMEOUT_S", "180")),
        max_retries=int(os.environ.get("MAX_RETRIES", "2")),
        llm_timeout_s=llm_timeout_s(),
        as_of_date=as_of_date(),
        max_queue_wait_s=float(os.environ.get("LLM_MAX_QUEUE_WAIT_S", "30")),
        breaker_failures=int(os.environ.get("BREAKER_FAILURES", "5")),
        breaker_cooldown_s=float(os.environ.get("BREAKER_COOLDOWN_S", "30")),
    )


def as_of_date() -> date:
    """AS_OF_DATE (YYYY-MM-DD) decides which rules are in force; default: today."""
    v = os.environ.get("AS_OF_DATE", "").strip()
    return date.fromisoformat(v) if v else date.today()


def supersession_path() -> Path:
    return _path("SUPERSESSION_PATH", "data/supersession.yaml")


def load_yaml(path: Path) -> dict:
    with open(path) as f:
        return _expand_env(yaml.safe_load(f) or {})


def load_models(path: Path) -> dict[str, ModelConfig]:
    data = load_yaml(path)
    models = [ModelConfig(**m) for m in data.get("models", [])]
    ids = [m.id for m in models]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate model ids in {path}")
    if not models:
        raise ValueError(f"no models configured in {path}")
    return {m.id: m for m in models}


def load_pipeline(path: Path) -> dict:
    return load_yaml(path)


def load_selection(path: Path, models: dict[str, ModelConfig], steps: list[str]) -> dict[str, StepSelection]:
    """Per-step model chains. Falls back to config order when optimize hasn't run yet,
    and drops ids that are no longer in models.yaml so a changed model set never crashes."""
    data = load_yaml(path) if path.exists() else {}
    raw = data.get("steps", {}) or {}
    fallbacks = data.get("fallbacks", {}) or {}
    # Before optimize has run: quality-first (priciest model first, as a proxy for capability).
    models = {k: v for k, v in models.items() if not v.judge_only}
    default_chain = sorted(models, key=lambda m: -(models[m].price_per_million_tokens.output
                                                   + models[m].price_per_million_tokens.input))
    # Models without a key can't answer; leave them out (unless nothing is configured at all,
    # so the API still returns a clear "env var X not set" error).
    if any(models[m].available for m in models):
        default_chain = [m for m in default_chain if models[m].available]
    out: dict[str, StepSelection] = {}
    for step in steps:
        sel = raw.get(step)
        if isinstance(sel, str):   # guide format: steps: {draft: model}, fallbacks: {draft: [...]}
            sel = {"model": sel, "fallbacks": fallbacks.get(step) or []}
        if sel and sel.get("model") == "skip":  # optional step turned off by the optimizer
            out[step] = StepSelection(model="skip")
            continue
        chain = []
        if sel:
            chain = [m for m in [sel.get("model"), *sel.get("fallbacks", [])] if m in default_chain]
        # Any configured model not in the chain is appended as a last-resort fallback.
        chain += [m for m in default_chain if m not in chain]
        out[step] = StepSelection(model=chain[0], fallbacks=chain[1:])
    return out


def load_dotenv(path: Path) -> None:
    """Minimal .env loader for local runs (docker compose passes .env itself). Never overrides
    variables already set in the environment."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        val = val.strip()
        if val[:1] in "\"'" and val[-1:] == val[:1]:
            val = val[1:-1]
        else:
            val = val.split(" #", 1)[0].strip()
        os.environ.setdefault(key.strip(), val)


@lru_cache
def settings() -> Settings:
    load_dotenv(ROOT / ".env")
    return load_settings()
