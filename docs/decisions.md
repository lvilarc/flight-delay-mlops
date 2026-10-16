## D-001: Columns excluded from the BTS download (2026-10-13)
- **Context:** The BTS On-Time table (FGJ) has 109 columns, and we download 24 months (2022-01 to 2023-12) by hand. Only pre-departure information may be used as features, and cancelled and diverted flights are removed.
- **Decision:** We do NOT download the Diverted Airport Information group (45 columns) and the Gate Return Information group (3 columns). We keep the other 61 columns, all classified in `configs/allowed_columns.yaml`.
- **Why:** Diverted airport columns are empty for the flights we keep (diverted flights are removed). Gate return columns are post-departure. Neither can be a feature, the label, a filter or a monitoring group.
- **Trade-off:** If we later want a dropped column, we must re-download all 24 months.
- **Owner:** Lucas

## D-002: Feature selection (2026-10-13)
- **Context:** Only information known before the scheduled departure may be used, and the evaluation endpoint sends raw BTS columns.
- **Decision:** `configs/allowed_columns.yaml` is the single source of truth: every CSV column is listed once as a feature, available-not-used or forbidden.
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