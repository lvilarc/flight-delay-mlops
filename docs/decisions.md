## D-001: Columns excluded from the BTS download (2026-10-13)
- **Context:** The BTS On-Time table (FGJ) has 109 columns, and we download 24 months (2022-01 to 2023-12) by hand. Only pre-departure information may be used as features, and cancelled and diverted flights are removed.
- **Decision:** We do NOT download the Diverted Airport Information group (45 columns) and the Gate Return Information group (3 columns). We keep the other 61 columns, all classified in `configs/allowed_columns.yaml`.
- **Why:** Diverted airport columns are empty for the flights we keep (diverted flights are removed). Gate return columns are post-departure. Neither can be a feature, the label, a filter or a monitoring group.
- **Trade-off:** If we later want a dropped column, we must re-download all 24 months.
- **Owner:** Lucas

## D-002: Feature selection (2026-10-13)
- **Context:** Only information known before the scheduled departure may be used, and the evaluation endpoint sends raw BTS columns.
- **Decision:** `configs/allowed_columns.yaml` is the single source of truth: every CSV column is listed once as an allowed feature, available-not-used or forbidden.
- **Why (EDA in `notebooks/01_eda_overview.ipynb`, 2022-2023):**
  - Features: scheduled departure/arrival time (strongest signal, via the hour); airline (severe delays 4-14% across airlines); origin/destination airport (4-11%); states (kept as a fallback for unseen airports); month and day of week (seasonality); day of month (kept, with a risk of learning one-off events); scheduled duration and distance (weak alone, kept for combinations).
  - Not used: redundant columns, identifiers, high-cardinality columns, and `YEAR` (evaluation is on future years).
  - Forbidden: post-departure, post-arrival or label-derived columns. A test must enforce it.
- **Status:** A starting point, open to discussion with the rest of the team. It can change as we learn more from experiments; any change is recorded here.
- **Owner:** Lucas

## D-003: Web framework for model serving (2026-10-14)
- **Context:** The project requires a containerized REST API with a `POST /classify` endpoint serving batch BTS records[cite: 15], strict input validation, clear error responses for malformed payloads, and high throughput.
- **Decision:** Use **FastAPI** (with Uvicorn and Pydantic) instead of Flask[cite: 15, 18].
- **Why (FastAPI vs. Flask):**
  - **Automatic validation:** Pydantic validates incoming schemas and types natively, satisfying the requirement for structured error responses on malformed input[cite: 16] without writing dozens of manual `try/except` checks in Flask.
  - **Built-in documentation:** Interactive Swagger UI (`/docs`) is generated automatically, streamlining testing and milestone demonstrations without third-party plugins.
  - **Throughput & Async:** Native ASGI execution via Uvicorn[cite: 18] handles concurrent batch requests more efficiently than Flask's default synchronous WSGI model.
- **Trade-off:** Requires learning Pydantic type models and maintaining schema definitions aligned with `configs/allowed_columns.yaml`, moving away from the simpler Flask codebase used in tutorials L02 and L03[cite: 1, 10].
- **Owner:** João (Area C)

## D-004: Calendar feature derivation and consistency in serving API (2026-10-16)
- **Context:** The model uses `MONTH`, `DAY_OF_WEEK`, and `DAY_OF_MONTH` for seasonality. While raw BTS CSVs contain these as individual columns, centralized evaluation payloads or API clients may send only `FL_DATE` or could pass contradictory calendar values.
- **Decision:** In the API schema (`FlightInstance`), keep `MONTH`, `DAY_OF_WEEK`, and `DAY_OF_MONTH` as optional fields, but enforce `FL_DATE` as the single source of truth:
  - If calendar features are omitted from the request payload, they are automatically computed from `FL_DATE` (using the BTS `DAY_OF_WEEK` convention: 1 = Monday ... 7 = Sunday).
  - If contradictory values are passed, they are aligned with `FL_DATE`.
- **Why:**
  - **API Robustness:** The endpoint accepts both full BTS records (from CSVs / evaluation client) and minimal payloads containing only `FL_DATE` without raising 422 errors or passing `None` values into the model.
  - **OpenAPI Schema Transparency:** Preserves BTS field names in the interactive OpenAPI / Swagger UI (`/docs`) for compliance with centralized evaluation expectations.
  - **Data Integrity:** Eliminates train-serve inconsistencies and prevents contradictory calendar inputs.
- **Trade-off:** Minimal parsing overhead for `FL_DATE` on incoming payloads, negligible compared to model inference latency.
- **Owner:** João (Area C)

## D-005: Link between the column contract and the API schema (2026-10-16)
- **Context:** The API schema (`src/api/schemas.py`) and `configs/allowed_columns.yaml` are separate files and could drift apart (training-serving skew).
- **Decision:**
  - `allowed_features` in the yaml is the menu of features a model may use; each model picks a subset in its training config.
  - The API accepts all allowed features plus `FL_DATE`, and ignores any other column.
  - `tests/test_schema_contract.py` fails CI if the schema differs from the allowed features, or contains forbidden columns or the label.
- **Why:** Keeps the schema explicit and readable while guaranteeing it matches the yaml. Switching models needs no API change.
- **Alternatives rejected:** Generating the schema from the yaml at runtime (harder to read, loses field docs); a feature store (too heavy for this project).
- **Owner:** Lucas

## D-006: MLflow logging and registry convention (2026-10-16)
- **Context:** Every training run, local or from CI, must be logged the same way so runs can be compared and every model traced back to its code, data and config.
- **Decision:**
  - **Server:** clients read `MLFLOW_TRACKING_URI` (dev: `http://localhost:5000`, prod: VM1). Never hardcoded.
  - **Experiment:** `flight-delay`. **Run name:** `<model>-<YYYYMMDD-HHMM>` (e.g. `lgbm-20261020-1430`).
  - **Params:** `model` (the name of the trained model), its hyperparameters only (not the other blocks in the config), `seed`, `features` (the subset used), `split_strategy`, `train_start`, `train_end`, `val_start`, `val_end`.
  - **Metrics (validation set):** `macro_f1` (main metric), plus `precision_<class>`, `recall_<class>` and `f1_<class>` for `on_time`, `moderate_delay`, `severe_delay`. `accuracy` is logged for reference only.
  - **Artifacts:** the model with its signature and an input example, the training config, the confusion matrix.
  - **Tags:** `git_commit`, `git_branch`, `git_dirty` (`true` if the run used uncommitted code), `author`, `data_version` (number of raw files + a short hash of their names and sizes).
  - **Registry:** model `flight-delay`. Alias `champion` is the version the API serves; `challenger` is a candidate under evaluation. Promotion means moving the `champion` alias. Every training run registers a new version and moves `challenger` to it; moving `champion` is a separate, deliberate step.
  - **Code:** `src/training/tracking.py` is the only training module that imports `mlflow`. It refuses to start a run if `MLFLOW_TRACKING_URI` is unset (otherwise MLflow silently writes to a local `./mlruns`).
- **Why:** Macro-F1 because the classes are imbalanced (79% / 14% / 7%), so accuracy hides poor delay detection. Aliases instead of stages because MLflow is moving away from stages, and the promotion history stays visible in the registry.
- **Status:** Open to discussion with the team; changes are recorded here.
- **Owner:** Lucas

## D-007: MLflow server setup (2026-10-16)
- **Context:** VM1 hosts the MLflow tracking server and model registry. We want the same setup on our laptops (dev) and on the VM (prod).
- **Decision:** MLflow server in Docker (`docker/mlflow.Dockerfile`, official image + Postgres driver), with Postgres as the backend store and a Docker volume as the artifact store. `docker-compose.dev.yml` and `deploy/vm1/docker-compose.yml` are the same, except that VM1 restarts the services automatically.
- **Why:**
  - Docker gives the same setup in dev and prod: if it works on a laptop, it works on VM1.
  - Postgres handles concurrent writes (teammates and CI logging at the same time) and is the usual production choice.
  - Versions are pinned (MLflow 3.16.1, Postgres 16.15) so every machine runs the same server.
  - Background job workers are turned off (`MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false`): they serve GenAI features we don't use, and cut the server's memory from about 1.2 GB to about 400 MB.
- **Trade-off:** Postgres is one more container and a password to manage (in `.env`, never committed). SQLite would be simpler but is less suited to concurrent writes.
- **Owner:** Lucas

## D-010: Self-hosted GitHub Actions runner on VM1 for CI/CD (2026-10-27)
- **Context:** The DEI virtual machines (VM1 and VM2) operate inside DEI's private network and are not reachable from the external internet without a VPN. Additionally, running tests, building containers, and training models on the 24-month BTS dataset (~4.5 GB) requires substantial memory, CPU, and local disk access that would quickly exhaust GitHub Actions' free hosted runner limits (7 GB RAM, 2,000 min/month).
- **Decision:** Run all GitHub Actions CI/CD workflows (`ci.yml`, `train.yml`, `deploy.yml`) on a **self-hosted GitHub Actions runner installed on VM1** (`runs-on: self-hosted`, running as a `systemd` service under a dedicated `github-runner` user in the `docker` and `mlops` groups):
  - **Continuous Integration (`ci.yml`):** Runs `ruff` linting, `pytest` unit/contract tests, and Docker build validation (`docker/api.Dockerfile` and `docker/train.Dockerfile`) directly on VM1 using its persistent local `uv` and Docker BuildKit caches.
  - **Training & Quality Gates (`train.yml`):** Mounts `/opt/flight-delay-mlops/data/raw` (read-only) into the training container, logs runs to local MLflow (`http://localhost:5000`), and evaluates `@challenger` vs. `@champion`.
  - **Continuous Deployment (`deploy.yml`):** Deploys promoted `champion` models and updates the serving stack on VM2 over the internal DEI network.
- **Why (Self-hosted runner on VM1):**
  - **Firewall & VPN bypass via outbound polling:** The runner on VM1 initiates an outbound HTTPS connection to GitHub (`port 443`). GitHub Actions orchestrates workflows inside DEI's private network without exposing inbound ports or maintaining brittle VPN tunnels inside cloud runners.
  - **Persistent local caching & zero cloud minute usage:** Unlike ephemeral `ubuntu-latest` VMs that redownload dependencies and Docker layers on every run, VM1 retains `~/.cache/uv` and Docker layer caches locally on disk, making CI runs faster while consuming zero GitHub Free minutes.
  - **Data locality (zero network transfer):** The 4.5 GB raw BTS dataset (`/opt/flight-delay-mlops/data/raw`) resides on VM1's local filesystem and mounts directly into containers without network downloads.
  - **Direct localhost access to MLflow (D-007):** Because MLflow on VM1 binds strictly to `127.0.0.1:5000` for security, running workflows on VM1 allows direct loopback communication without exposing MLflow externally.
  - **Workload isolation (protecting VM2 serving latency):** Placing the runner on VM1 rather than VM2 guarantees that CPU/RAM spikes during CI, Docker builds, or model training never starve the live FastAPI `/classify` endpoint on VM2 during centralized evaluation rounds.
- **Trade-off:** Since VM1 has a single runner instance, jobs execute sequentially on VM1 (mitigated via workflow `concurrency` cancellation for superseded commits) and require pruning dangling Docker layers (`docker image prune -f`) so VM1's disk does not fill up.
- **Owner:** João (Area C)

