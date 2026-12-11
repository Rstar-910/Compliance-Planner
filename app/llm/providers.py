"""HTTP adapters for the two supported wire protocols.

Each adapter takes a ModelConfig + ChatRequest and returns (text, input_tokens, output_tokens),
raising the typed errors from `types.py`. Raw httpx (no vendor SDK) keeps both paths identical
in retry/timeout behaviour and lets any OpenAI-compatible server (Groq, Gemini, Ollama,
vLLM, OpenRouter...) work with only a base_url change.
"""
from __future__ import annotations

import email.utils
import time

import httpx

from app.config import ModelConfig
from app.llm.types import (
    AuthError,
    BadRequestError,
    ChatRequest,
    DailyQuotaExceeded,
    JSONGenerationError,
    LLMTimeout,
    ModelUnavailable,
    ProviderError,
    RateLimitError,
)


def _retry_after(resp: httpx.Response) -> float | None:
    for header in ("retry-after", "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
        v = resp.headers.get(header)
        if not v:
            continue
        try:
            return float(v.rstrip("s")) if not v.endswith("ms") else float(v[:-2]) / 1000
        except ValueError:
            try:  # HTTP-date form
                dt = email.utils.parsedate_to_datetime(v)
                return max(0.0, dt.timestamp() - time.time())
            except (TypeError, ValueError):
                continue
    return None


def _raise_for_status(resp: httpx.Response, model_id: str) -> None:
    if resp.status_code < 400:
        return
    body = resp.text[:300]
    s = resp.status_code
    if s == 429:
        low = resp.text.lower()
        if any(k in low for k in ("per day", "(tpd)", "(rpd)", "perday", "daily")):
            raise DailyQuotaExceeded(f"{model_id}: daily quota exhausted: {body}", retry_after=_retry_after(resp))
        raise RateLimitError(f"{model_id}: 429 {body}", retry_after=_retry_after(resp))
    if s in (401, 403):
        raise AuthError(f"{model_id}: {s} {body}")
    if s in (408, 409, 425) or s >= 500:  # 529 = Anthropic overloaded
        raise ProviderError(f"{model_id}: {s} {body}", status=s)
    if s == 400 and ("failed to generate json" in resp.text.lower() or "json_validate_failed" in resp.text):
        try:   # Groq returns the rejected text: it was generated, so it may be billed
            generated = len(str((resp.json().get("error") or {}).get("failed_generation") or "")) // 3
        except (ValueError, AttributeError):
            generated = 0
        raise JSONGenerationError(f"{model_id}: provider rejected output as invalid JSON", generated_tokens=generated)
    raise BadRequestError(f"{model_id}: {s} {body}")


async def _post(client: httpx.AsyncClient, cfg: ModelConfig, url: str, headers: dict, body: dict) -> dict:
    try:
        resp = await client.post(url, headers=headers, json=body, timeout=cfg.timeout_s)
    except httpx.TimeoutException as e:
        raise LLMTimeout(f"{cfg.id}: timed out after {cfg.timeout_s}s") from e
    except httpx.TransportError as e:
        raise ProviderError(f"{cfg.id}: transport error {type(e).__name__}: {e}") from e
    _raise_for_status(resp, cfg.id)
    try:
        return resp.json()
    except ValueError as e:
        raise ProviderError(f"{cfg.id}: non-JSON response") from e


async def call_openai(client: httpx.AsyncClient, cfg: ModelConfig, req: ChatRequest) -> tuple[str, int, int]:
    url = cfg.base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"
    body: dict = {
        "model": cfg.model,
        "messages": req.messages,
        cfg.max_tokens_param: min(req.max_tokens, cfg.max_output_tokens),
    }
    temp = req.temperature if req.temperature is not None else cfg.temperature
    if temp is not None:
        body["temperature"] = temp
    if req.json_mode and cfg.json_mode:
        body["response_format"] = {"type": "json_object"}
    body.update(cfg.extra_body)
    # A provider-side JSON rejection raises JSONGenerationError; the router retries without JSON mode.
    data = await _post(client, cfg, url, headers, body)
    try:
        msg = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as e:
        raise ProviderError(f"{cfg.id}: unexpected response shape: {str(data)[:200]}") from e
    text = msg.get("content") or ""
    usage = data.get("usage") or {}
    in_tok = usage.get("prompt_tokens")
    out_tok = usage.get("completion_tokens")
    if in_tok is None:
        in_tok = req.estimate_input_tokens()
    if out_tok is None:
        out_tok = len(text) // 3 + 1
    if not text.strip():
        # e.g. a reasoning model spent its whole budget thinking; retrying elsewhere helps.
        raise ProviderError(f"{cfg.id}: empty completion (finish_reason={data['choices'][0].get('finish_reason')})")
    return text, int(in_tok), int(out_tok)


async def call_anthropic(client: httpx.AsyncClient, cfg: ModelConfig, req: ChatRequest) -> tuple[str, int, int]:
    base = cfg.base_url.rstrip("/")
    url = base + ("/messages" if base.endswith("/v1") else "/v1/messages")
    headers = {"Content-Type": "application/json", "anthropic-version": "2023-06-01"}
    if cfg.api_key:
        headers["x-api-key"] = cfg.api_key
    system = "\n\n".join(m["content"] for m in req.messages if m["role"] == "system")
    messages = [m for m in req.messages if m["role"] != "system"]
    body: dict = {
        "model": cfg.model,
        "max_tokens": min(req.max_tokens, cfg.max_output_tokens),
        "messages": messages,
    }
    if system:
        body["system"] = system
    temp = req.temperature if req.temperature is not None else cfg.temperature
    if temp is not None:
        body["temperature"] = temp
    body.update(cfg.extra_body)
    data = await _post(client, cfg, url, headers, body)
    blocks = data.get("content") or []
    text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    usage = data.get("usage") or {}
    in_tok = (usage.get("input_tokens") or 0) + (usage.get("cache_creation_input_tokens") or 0) \
        + (usage.get("cache_read_input_tokens") or 0)
    out_tok = usage.get("output_tokens") or (len(text) // 3 + 1)
    if not text.strip():
        raise ProviderError(f"{cfg.id}: empty completion (stop_reason={data.get('stop_reason')})")
    return text, int(in_tok or req.estimate_input_tokens()), int(out_tok)


ADAPTERS = {"openai": call_openai, "anthropic": call_anthropic}


async def call_model(client: httpx.AsyncClient, cfg: ModelConfig, req: ChatRequest) -> tuple[str, int, int]:
    if not cfg.available:
        raise ModelUnavailable(f"{cfg.id}: environment variable {cfg.api_key_env} is not set")
    return await ADAPTERS[cfg.api](client, cfg, req)
