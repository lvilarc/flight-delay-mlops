# Multi-stage/reproducible container for the model training pipeline.
# Installs the 'train' dependency group (LightGBM, scikit-learn, MLflow, PyYAML).

FROM python:3.12-slim AS base

# Install uv binary from official image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

# Install system dependencies:
# - libgomp1: OpenMP runtime required by LightGBM on Linux
# - git: used by tracking metadata to capture commit, branch, and author tags
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    git \
    && rm -rf /var/lib/apt/lists/*

# Prevent Python from writing .pyc files and enable unbuffered output
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Cache layer: copy only package manifests first
COPY pyproject.toml uv.lock ./

# Install core dependencies and the 'train' group into /app/.venv
RUN uv sync --frozen --no-install-project --no-dev --group train

# Copy application source code and configurations
COPY src/ ./src/
COPY configs/ ./configs/

# Create mount points for data and artifacts
RUN mkdir -p /app/data /app/artifacts

# Default entrypoint runs the training script; CLI overrides can be passed directly as CMD arguments
ENTRYPOINT ["python", "-m", "src.training.train"]
CMD []
