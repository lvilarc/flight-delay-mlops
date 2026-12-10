# The monitoring job (src/monitoring/job.py): reads the API's prediction logs and the served
# model's monitoring files, and serves the drift and performance numbers on /metrics (port 9105)
# for Prometheus. Runs on VM3 next to the API (deploy/app/docker-compose.yml).
#
# Build from the repository root:
#   docker build -f docker/monitor.Dockerfile -t flight-monitor:v1 .

FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.21 /uv /bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Only the core dependencies and the monitor group: no mlflow, lightgbm or fastapi
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev --group monitor

# The job imports src/monitoring and the metric code of src/training (evaluate.py, labels.py)
COPY src/ ./src/

EXPOSE 9105

# Healthy once the first round has run and /metrics answers
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:9105/metrics').read()" || exit 1

CMD ["python", "-m", "src.monitoring.job"]
