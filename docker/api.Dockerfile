# Production container for the FastAPI flight delay prediction service.
# Builds using Astral's uv for fast, reproducible dependency resolution.

FROM python:3.12-slim AS base

# Install uv binary from the official image
COPY --from=ghcr.io/astral-sh/uv:0.12.21 /uv /bin/uv

# Install OpenMP runtime required by LightGBM when serving tree-based models on Linux
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Prevent Python from writing .pyc files and enable unbuffered logging
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Cache layer: copy only package manifests first
COPY pyproject.toml uv.lock ./

# Install only the core dependencies and the 'serve' group into /app/.venv
RUN uv sync --frozen --no-install-project --no-dev --group serve

# Copy application source code and create artifacts mount directory
COPY src/ ./src/
RUN mkdir -p /app/artifacts

# Expose API port
EXPOSE 8000

# In-container healthcheck using standard library urllib
HEALTHCHECK --interval=15s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health').read()" || exit 1

# Start Uvicorn ASGI server
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
