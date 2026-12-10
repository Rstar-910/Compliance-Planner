FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed \
    INDEX_DIR=/app/index \
    LEDGER_PATH=/app/state/ledger.sqlite \
    HF_HUB_DISABLE_PROGRESS_BARS=1

WORKDIR /app
# tesseract: OCR fallback for PDF pages whose text layer misses words (e.g. doc 03 rules C.4, I.h)
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv

# Pinned dependencies first (own layer: code changes don't reinstall them). requirements-dev.txt is
# requirements.txt plus pytest/ruff, so the test suite runs in the image: docker compose run --rm planner pytest
COPY requirements-dev.txt ./
RUN uv pip install --system --no-cache -r requirements-dev.txt
COPY pyproject.toml ./
COPY app ./app
COPY eval ./eval
COPY optimize ./optimize
RUN uv pip install --system --no-cache --no-deps -e .

COPY documents ./documents
COPY data/supersession.yaml ./data/supersession.yaml
COPY config ./config
COPY scripts ./scripts
COPY tests ./tests

# Build the retrieval index (OCR, chunking, and download of the local embedding model) at image
# build time, so the container starts fast and needs no network for retrieval.
RUN ingest

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
  CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://localhost:8000/health', timeout=4)" || exit 1
CMD ["serve"]
