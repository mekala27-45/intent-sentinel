# syntax=docker/dockerfile:1
# Multi-stage build. Native aarch64 & amd64 (manylinux wheels for all deps).

# ---- builder: install deps into an isolated venv --------------------------
FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt ./
RUN pip install -U pip && pip install -r requirements.txt

# Editable install so intent_sentinel.config.PROJECT_ROOT resolves to /app,
# where config/ lives at runtime.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps -e .

# ---- runtime: slim image with only what serving/pipeline need -------------
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/opt/venv/bin:$PATH"
# libgomp1: OpenMP runtime required by LightGBM. make: run pipeline targets.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 make \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /app/src ./src
COPY pyproject.toml Makefile README.md ./
COPY config ./config
COPY scripts ./scripts

# Run as non-root.
RUN useradd --create-home --uid 10001 appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "intent_sentinel.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
