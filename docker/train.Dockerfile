# Reproducible container for the model training pipeline.
# Installs the 'train' dependency group (LightGBM, scikit-learn, MLflow, PyYAML).

FROM python:3.12-slim AS base

# Install uv binary from official image
COPY --from=ghcr.io/astral-sh/uv:0.12.21 /uv /bin/uv

# Install system dependencies:
# - libgomp1: OpenMP runtime required by LightGBM on Linux
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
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

# Git lineage for the MLflow tags (D-006): .git is not copied in, so the build bakes in which commit
# the code came from. Kept last so a new commit only rebuilds this layer. Build with:
#   --build-arg GIT_COMMIT=$(git rev-parse HEAD) --build-arg GIT_BRANCH=<branch>
#   --build-arg GIT_DIRTY=$(test -z "$(git status --porcelain)" && echo false || echo true)
# Who triggered the run is not part of the image: pass -e GITHUB_ACTOR -e GITHUB_ACTIONS at docker run,
# so the author tag is right and tracking.py refuses to train from CI with an unknown commit.
ARG GIT_COMMIT=""
ARG GIT_BRANCH=""
ARG GIT_DIRTY=""
ENV GIT_COMMIT=$GIT_COMMIT \
    GIT_BRANCH=$GIT_BRANCH \
    GIT_DIRTY=$GIT_DIRTY

# Default entrypoint runs the training script; CLI overrides can be passed directly as CMD arguments
ENTRYPOINT ["python", "-m", "src.training.train"]
CMD []
