"""Logging: every line carries the request ID, and secrets never reach the log.

- request_id: a context variable set for the duration of one /v1/plan request. asyncio tasks and
  asyncio.to_thread copy it, so lines from the router, planner and retriever carry it too.
- Redaction happens on the final formatted line, so it covers messages, arguments and
  tracebacks alike: the values of environment variables that look like secrets (…KEY, …TOKEN,
  …SECRET, …PASSWORD) and common key formats (Bearer tokens, sk-…, gsk_…, nvapi-…, AIza…).
"""
from __future__ import annotations

import contextvars
import logging
import os
import re

request_id: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

_SECRET_ENV = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD)", re.I)
_PATTERNS = [
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"(?i)((?:x-api-key|api[_-]?key|authorization)[\"']?\s*[:=]\s*[\"']?)[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"\b(?:sk-ant-|sk-|gsk_|nvapi-|AIza)[A-Za-z0-9_-]{10,}"),
]
MASK = "[REDACTED]"


def _secret_values() -> list[str]:
    vals = {v for k, v in os.environ.items() if _SECRET_ENV.search(k) and v and len(v) >= 8}
    return sorted(vals, key=len, reverse=True)      # longest first: no partial masking


def redact(text: str, secrets: list[str] | None = None) -> str:
    for v in _secret_values() if secrets is None else secrets:
        text = text.replace(v, MASK)
    for p in _PATTERNS:
        text = p.sub(lambda m: (m.group(1) if m.groups() else "") + MASK, text)
    return text


class RequestFormatter(logging.Formatter):
    def __init__(self):
        super().__init__("%(asctime)s %(levelname)s %(name)s [%(request_id)s] %(message)s")
        self._secrets = _secret_values()

    def format(self, record: logging.LogRecord) -> str:
        record.request_id = request_id.get()
        return redact(super().format(record), self._secrets)


def setup_logging(level: str | None = None) -> None:
    """Install the request-ID + redaction formatter on the root logger (idempotent)."""
    root = logging.getLogger()
    root.setLevel(level or os.environ.get("LOG_LEVEL", "INFO"))
    if not any(isinstance(h.formatter, RequestFormatter) for h in root.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(RequestFormatter())
        root.handlers = [handler]
    for noisy in ("httpx", "httpcore", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
