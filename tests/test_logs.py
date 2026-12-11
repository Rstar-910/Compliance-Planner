"""Request-ID logging, secret redaction, and what error messages may reveal."""
import io
import logging

import httpx
import pytest

from app.llm.types import AllModelsFailed, ModelUnavailable, ProviderError
from app.logs import MASK, RequestFormatter, redact, request_id
from tests.paths import HAS_INDEX
from tests.test_pipeline_api import SCENARIO, FakeLLM, index, models_yaml, runtime  # noqa: F401  (fixtures below)

KEY = "gsk_live_1234567890abcdefXYZ"


def test_redact_masks_env_secrets_and_key_formats(monkeypatch):
    monkeypatch.setenv("SOME_PROVIDER_API_KEY", "plainsecretvalue99")
    text = ("calling with plainsecretvalue99; Authorization: Bearer abc.def.ghijklmnop; "
            f"body={{'api_key': 'zzzzzzzzzzzz'}}; {KEY}; nvapi-ABCDEFGHIJKLMNOP; model=llama-3")
    out = redact(text)
    for secret in ("plainsecretvalue99", "abc.def.ghijklmnop", "zzzzzzzzzzzz", KEY, "nvapi-ABCDEFGHIJKLMNOP"):
        assert secret not in out
    assert out.count(MASK) == 5 and "model=llama-3" in out and "Bearer " in out


def test_formatter_adds_request_id_and_redacts_tracebacks(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(RequestFormatter())
    log = logging.getLogger("t.logs")
    log.addHandler(handler)
    try:
        token = request_id.set("req-7")
        try:
            raise RuntimeError(f"provider said: invalid key {KEY}")
        except RuntimeError:
            log.exception("call failed")
        request_id.reset(token)
        log.warning("outside a request")
    finally:
        log.removeHandler(handler)
    lines = stream.getvalue()
    assert "[req-7] call failed" in lines and "[-] outside a request" in lines
    assert KEY not in lines and MASK in lines


def test_public_error_summary_never_contains_provider_text():
    e = AllModelsFailed("draft", [
        ("m1", ProviderError(f"m1: 500 {{\"error\": \"upstream echoed key {KEY}\"}}", status=500)),
        ("m2", ModelUnavailable("m2: env var NV_API_KEY not set")),
    ])
    public = e.public_summary()
    assert "m1: upstream_error (HTTP 500)" in public
    assert "echoed" not in public and KEY not in public
    assert "env var NV_API_KEY not set" in public


@pytest.mark.skipif(not HAS_INDEX, reason="index not built (run `ingest`)")
async def test_log_lines_during_a_request_carry_its_id(index, models_yaml, tmp_path):  # noqa: F811
    from app.api import create_app
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(RequestFormatter())
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        rt = runtime(index, models_yaml, tmp_path, FakeLLM(bad_json_once=True))   # planner logs a repair
        app = create_app(rt)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
                r = await c.post("/v1/plan", json={"scenario": SCENARIO}, headers={"X-Request-ID": "trace-me"})
    finally:
        root.removeHandler(handler)
    assert r.status_code == 200
    lines = [line for line in stream.getvalue().splitlines() if "trace-me" in line]
    assert any("planner" in line and "invalid JSON" in line for line in lines)       # from inside the pipeline
    assert any("POST /v1/plan -> 200" in line for line in lines)                 # the request summary line
