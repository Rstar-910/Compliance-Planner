"""A fault-injecting OpenAI-compatible provider for load and chaos tests (no real model, no cost).

    python -m scripts.fake_llm_server            # listens on :9000
    POST /v1/chat/completions   answers each pipeline step with valid JSON (see tests/fake_llm.py)
    GET  /stats                 per-model request counts and the max requests seen in any 60 s window

Behaviour is chosen by the requested model name, so one config can mix healthy and broken models:
    *-flaky   : CHAOS_500_RATE of calls return 500 (default 0.3)
    *-limited : enforces CHAOS_RPM requests/minute itself and returns 429 + Retry-After beyond it
    *-slow    : CHAOS_TIMEOUT_RATE of calls hang for 120 s (default 0.2) -> client timeouts
    *-down    : always 503
Every call sleeps CHAOS_LATENCY_S (default 0.3 s) to look like a real model.
"""
from __future__ import annotations

import asyncio
import os
import random
import time
from collections import defaultdict, deque

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from tests.fake_llm import FakeLLM

app = FastAPI()
_fake = FakeLLM()
_calls: dict[str, deque] = defaultdict(deque)
_max_rpm: dict[str, int] = defaultdict(int)
_totals: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

R500 = float(os.environ.get("CHAOS_500_RATE", "0.3"))
RTIMEOUT = float(os.environ.get("CHAOS_TIMEOUT_RATE", "0.2"))
RPM = int(os.environ.get("CHAOS_RPM", "30"))
LATENCY = float(os.environ.get("CHAOS_LATENCY_S", "0.3"))


class _Cfg:  # the bits of ModelConfig FakeLLM looks at
    def __init__(self, model):
        self.id = model


class _Req:
    def __init__(self, messages):
        self.messages = messages


def _track(model: str) -> int:
    now = time.monotonic()
    q = _calls[model]
    q.append(now)
    while q and now - q[0] > 60:
        q.popleft()
    _max_rpm[model] = max(_max_rpm[model], len(q))
    return len(q)


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    model = body.get("model", "m")
    in_window = _track(model)
    _totals[model]["requests"] += 1
    await asyncio.sleep(LATENCY * random.uniform(0.5, 1.5))
    if model.endswith("-down"):
        _totals[model]["503"] += 1
        return JSONResponse({"error": {"message": "service unavailable"}}, status_code=503)
    if model.endswith("-limited") and in_window > RPM:
        _totals[model]["429"] += 1
        return JSONResponse({"error": {"message": "rate limit"}}, status_code=429, headers={"Retry-After": "2"})
    if model.endswith("-flaky") and random.random() < R500:
        _totals[model]["500"] += 1
        return JSONResponse({"error": {"message": "internal error"}}, status_code=500)
    if model.endswith("-slow") and random.random() < RTIMEOUT:
        _totals[model]["hang"] += 1
        await asyncio.sleep(120)
    text, tin, tout = await _fake(None, _Cfg(model), _Req(body["messages"]))
    _totals[model]["200"] += 1
    return {"id": "fake", "object": "chat.completion", "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": tin, "completion_tokens": tout, "total_tokens": tin + tout}}


@app.get("/stats")
async def stats():
    return {m: {**_totals[m], "max_requests_in_60s": _max_rpm[m]} for m in _totals}


@app.post("/reset")
async def reset():
    _calls.clear(), _max_rpm.clear(), _totals.clear()
    return {"ok": True}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "9000")), log_level="warning")
