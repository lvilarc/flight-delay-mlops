# Flight Delay MLOps

An end-to-end MLOps system that predicts, before departure, whether a US domestic flight will arrive **on time**, with a **moderate delay** or with a **severe delay**.

The model is one component. The project covers everything around it: versioned data, reproducible training, a model registry, tested and automated deploys with rollback, live monitoring, and retraining when performance drops.

## Architecture

The system runs on three virtual machines inside a private network, each with one role.

![Architecture: VM1 builds and trains, then deploys to staging on VM2 and to production on VM3](docs/images/architecture.svg)

When performance drops, VM1 also copies the prediction logs from VM3 to retrain the model with them.

| Environment | Role | Services |
|---|---|---|
| **VM1** | Build, train, store | GitHub Actions runner, MLflow with PostgreSQL, Docker registry, DVC storage |
| **VM2** | Staging | The production stack, with the candidate model |
| **VM3** | Production | Prediction API, monitoring job, Prometheus, Grafana, node-exporter |

**Design principles**

- **Build once, deploy the same image.** CI builds, tests and publishes each image. Training and deploys use that image and never rebuild it.
- **Nothing reaches production without staging.** Both the code and the model must pass a deploy on VM2 first.
- **Everything is traceable.** Each model records the commit, the data version and the configuration that produced it.
- **Deploys recover by themselves.** If a check fails, the previous model and images are restored.
- **A person approves every new model.** Training, testing and staging are automated. Promotion is a decision.
- **Small attack surface.** Only the API is exposed. MLflow, the registry, Prometheus and Grafana listen on localhost and are reached over SSH.

## From code to production

![Pipeline: a pull request is an experiment; main goes through training, holdout, staging, promotion, production and monitoring](docs/images/pipeline.svg)

A pull request can be trained to see if an idea helps, but **only `main` reaches staging and production**. A change that does not touch the model, such as the API or the dashboard, skips training: it goes from CI to staging, and then to production.

A model moves through the MLflow registry with two aliases: `challenger` is the candidate that was tested, and `champion` is the one in production.

### Workflows

| Workflow | Starts | What it does |
|---|---|---|
| [**CI**](.github/workflows/ci.yml) | Pull requests and pushes to `main` | Lints, tests, checks the alert rules, builds and smoke-tests the images, then publishes them |
| [**Train**](.github/workflows/train.yml) | Manual | Checks the data version, trains and logs the run. Only runs from `main` register a model |
| [**Holdout**](.github/workflows/holdout.yml) | Manual, or after Retrain | Scores the candidate and the champion on the same flights, and marks the candidate as `challenger` |
| [**Promote**](.github/workflows/promote.yml) | Manual | Makes the `challenger` the new `champion`, if it was tested and passed staging |
| [**Deploy**](.github/workflows/deploy.yml) | After Holdout (staging) or Promote (production), or manual | Ships the model, images and configuration, checks the result and rolls back on failure |
| [**Retrain**](.github/workflows/retrain.yml) | Every 6 hours, or manual | Checks live performance. If it dropped, retrains with the newest labelled flights and starts Holdout |

## Serving

The API is a FastAPI service in a container.

| Endpoint | Purpose |
|---|---|
| `POST /classify` | Predicts the delay class of a batch of flights |
| `POST /labels` | Receives the real outcome of those flights, hours later |
| `GET /health` | Reports the API status and the model version being served |
| `GET /metrics` | Service metrics for Prometheus |
| `GET /docs` | Interactive API documentation |

Every prediction and every label is logged. Those logs feed both the monitoring and the retraining.

## Monitoring

| Layer | What is watched | Source |
|---|---|---|
| **Infrastructure** | CPU, memory and disk of the VM | node-exporter |
| **Service** | Traffic, latency, errors, fallback answers | API |
| **Data** | Drift and values never seen in training | Monitoring job |
| **Model** | Live performance against the test score, overall and per airline and airport | Monitoring job |

Prometheus collects the metrics and evaluates the alerts, and Grafana shows them. The dashboard and the alert rules are code: versioned, reviewed and deployed with the application.

## Project structure

```text
.
├── .github/workflows/     CI, training, testing, promotion, deploy and retraining
├── configs/               Training configuration and the contract of allowed columns
├── data/                  Data version files (the data itself stays in DVC, on VM1)
├── deploy/
│   ├── app/               Stack of staging and production: API, monitoring, Prometheus, Grafana
│   └── vm1/               MLflow, PostgreSQL and the image registry
├── docker/                One Dockerfile per image: API, training, monitoring, MLflow
├── docs/decisions.md      Architecture decision records
├── notebooks/             Data exploration and the analysis behind the alert limits
├── scripts/               Dashboard generator and API smoke test
├── src/
│   ├── api/               Prediction service, input validation, logs and service metrics
│   ├── monitoring/        Drift and performance checks on the live flights
│   └── training/          Data loading, training, evaluation, promotion and retraining
└── tests/                 Unit, contract and integration tests
```

## Running locally

Requires [uv](https://docs.astral.sh/uv/) and Docker.

```bash
# Install the dependencies
uv sync --group dev --group serve --group train --group monitor

# Lint and test
uv run ruff check .
uv run pytest

# Start MLflow on http://localhost:5000
cp .env.example .env
docker compose -f docker-compose.dev.yml up -d

# Start the API on http://localhost:8000/docs
uv run uvicorn src.api.main:app --port 8000
```

Without a model, the API still starts and answers with a simple fallback rule. Training runs on VM1, where the data is, through the *Train* workflow.

## Technology

| Area | Tools |
|---|---|
| Language and packaging | Python 3.12, uv |
| Model | LightGBM, scikit-learn |
| Experiments and registry | MLflow, PostgreSQL |
| Data versioning | DVC |
| Serving | FastAPI, Pydantic, Uvicorn |
| CI/CD | GitHub Actions on a self-hosted runner, Docker |
| Monitoring | Prometheus, Grafana, node-exporter |
| Quality | pytest, Ruff, promtool |

## Design decisions

The reasons behind each choice, with the alternatives and trade-offs, are in [docs/decisions.md](docs/decisions.md).
