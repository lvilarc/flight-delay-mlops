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
  - **Fold runs:** with a cross-validated split (`expanding` or `blocked`, D-009) each fold is a run nested under the training run, named `fold-<n>`. It has the same tags as its parent, the params `fold`, `train_start`, `train_end`, `val_start`, `val_end`, the metrics below plus `fit_seconds` and its own confusion matrix. Its model is not logged: folds only measure the config. With `calendar` (one fixed holdout) there are no fold runs.
  - **Params:** `model` (the name of the trained model), its hyperparameters only (not the other blocks in the config), `seed`, `features` (the subset used), `split_strategy`, `n_folds` (1 for `calendar`), `train_start`/`train_end` (the days the registered model was trained on), `val_start`/`val_end` (from the first fold's validation start to the last fold's end), `test_start`/`test_end` (held out for promotion, never loaded during training).
  - **Metrics (validation set):** `macro_f1` (main metric), plus `precision_<class>`, `recall_<class>` and `f1_<class>` for `on_time`, `moderate_delay`, `severe_delay`. `accuracy` is logged for reference only, `fit_seconds` for cost. With folds the training run logs the mean of each metric over the folds under the same names, plus `macro_f1_std` (how much the folds disagree) and `final_fit_seconds`.
  - **Artifacts:** the model with its signature and an input example, the training config, the confusion matrix (with folds: the fold matrices added up).
  - **Tags:** `git_commit`, `git_branch`, `author`, `data_version` (`dvc-<md5>` from the workflow's data check, D-021).
  - **Update (2026-12-09):** `git_dirty` was dropped. Training and registration only happen through the workflows (D-010, D-019), whose images are built from a clean checkout, so it was always `false`. The registry is protected by MLflow being reachable only on VM1's localhost (D-007), not by checks in the code, which anyone with that access could change. Older runs keep the tag.
  - **Registry:** model `flight-delay`. Alias `champion` is the version the API serves; `challenger` is a candidate under evaluation. Promotion means moving the `champion` alias. Every training run registers a new version and moves `challenger` to it; moving `champion` is a separate, deliberate step, decided on the test period. With `calendar` the registered model is the one trained on the holdout's train days; with folds it is trained again on the whole development period (every day before the test) after the folds.
  - **Code:** `src/training/tracking.py` is the only training module that imports `mlflow`. It refuses to start a run if `MLFLOW_TRACKING_URI` is unset (otherwise MLflow silently writes to a local `./mlruns`), and refuses a fold run outside a training run.
- **Why:** Macro-F1 because the classes are imbalanced (79% / 14% / 7%), so accuracy hides poor delay detection. Aliases instead of stages because MLflow is moving away from stages, and the promotion history stays visible in the registry. Nested fold runs instead of `fold<n>_` metric names because each fold then looks like a single-split run (same metric names, its own dates and confusion matrix), and the parent's mean keeps `macro_f1` comparable between `calendar` and cross-validated runs. The test period is kept out of training runs so that models are chosen on the folds and only confirmed on the test.
- **Update (2026-10-27):** added fold runs, `n_folds`, `test_start`/`test_end`, `macro_f1_std` and `final_fit_seconds` for the cross-validated splits of D-009.
- **Update (2026-10-29):** added the params `decision_rule` and `decision_cost`, and the metrics `expected_cost`, `expected_cost_std` and `log_loss` (D-011). D-011 proposes `expected_cost` as the main metric instead of `macro_f1`.
- **Update (2026-12-07):** the test period is now scored. `python -m src.training.holdout --version <n>` (or `--alias challenger`) loads a registered version, scores it on the `test_start`..`test_end` its own run kept out, with the run's own `train.yaml` (features, decision rule), and logs into that run: `test_<metric>` for every metric above (next to the fold metrics, which keep their names), `test_confusion_matrix.csv`, and `test_evaluation.json` with the share of each predicted and true class and `macro_f1` per `monitoring_groups` value (carrier, origin airport). The version gets the tags `test_macro_f1` and `test_expected_cost`. Promotion stays manual: the command moves no alias; `champion` is moved by hand after comparing the test numbers of challenger and champion. The folds still choose the config and the test only confirms the finalist, so the test does not become one more validation set. The predicted shares show a model that predicts almost one class (which accuracy hides), the subgroup scores a model that is better on average but worse for one carrier or airport. The champion's `test_evaluation.json` is also the baseline of the monitoring (D-014 to D-016).
- **Update (2026-12-08):** test and promotion run from GitHub, on VM1, and each alias has one meaning: `challenger` is the version someone chose and tested, `champion` is what the API serves, and only the challenger can become champion. The flow from a change to a champion:
  1. **Experiment:** a pipeline change goes in a PR; its branch is trained and scored on the folds, never registered (D-019). The fold metrics decide whether the change is merged.
  2. **Register:** every run from `main` registers a version, with or without overrides (logged in the run's `train.yaml`, so the version stays reproducible). Registering moves no alias: it is not choosing.
  3. **Test:** a person picks the best registered version on the fold metrics and runs Actions → *Holdout* with its number. It scores the version on its test period (`holdout.py`, above) and makes it `challenger`. Nothing stops testing every version, but choosing among them by their test numbers would make the test one more validation set, so only the finalist is tested. Testing the current champion gives it test numbers and leaves `challenger` where it is.
  4. **Promote:** a person compares the test tags of `challenger` and `champion` in the registry and runs Actions → *Promote*. It has no input: it moves `champion` to the current `challenger`, and refuses when there is no challenger, when it was never tested, or when it already is the champion. The new champion is tagged `previous_champion` for a rollback. Promoting does not deploy (D-020).

  *Holdout* and *Promote* use the image of the latest commit of `main`, whatever version they handle: the model comes from the registry and the test period and config from its run, so the image only brings the scoring code, and one scoring code keeps every version comparable. *Holdout* first checks that VM1's data matches `main`'s `data/raw.dvc` (D-021). The test periods of champion and challenger are the same while both are trained on the same data; once new data moves the split they are not, and the comparison will need both scored on the challenger's test period.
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

## D-008: Dataset temporal splitting (2026-10-17)
- **Context:** The dataset must be split into 3 sets: *Training* for learning patterns and optimizing model parameters, *Validation* for tuning of hyperparameters and detecting overfitting and *Testing* for a final unbiased performance evaluation.
- **How and Why** The model is trained on the training set, evaluated on the validation set and tweaked according to the results on the validation set. Finaly, the model that performed the best on the validation test is picked, and the results are confirmed on the test set. Temporal splitting will be used to simulate what is done in the real cenario of production: the model is trained with the history of the past to make predictions of the future. If a standard random division was used, data leakage would be a problem as the model would very likely be learning with patterns of the "future" to predict the "past".
- **Decision:** A 70/15/15 splitting was chosen, respectively, as it is a common split ratio of datasets in machine learning. Moreover, divison will be made taking into account dates/time (temporal splitting).
- **Update:** After discussion with the team, 70/15/15 and 50/25/25 (2022 for training, first half of 2023 for validation, second half of 2023 for testing) will be used only as an inicial fixed splits for experimenting. Cross validation in time series and cross validation with blocked split will be made (refer do D-009). 
- **References**
  - https://www.lightly.ai/blog/train-test-validation-split
  - https://developers.google.com/machine-learning/crash-course/overfitting/dividing-datasets
  - https://datature.io/glossary/dataset-splitting
  - https://www.researchgate.net/figure/Data-splitting-strategy-based-on-temporal-splitting-The-data-set-is-split-into-train_fig1_37839326
- **Owner:** Miguel

## D-009: Time-series cross-validation strategies (2026-10-21)
- **Context:** The initial temporal holdouts in D-008 provide a useful first benchmark, but a single train/validation/test split can make model selection dependent on one particular period. The data is ordered in time, and the production use case is to predict future flights from historical flights. Therefore, conventional random K-fold cross-validation is not appropriate because it can train on future observations and evaluate on past observations. However, for the sake of experimenting and comparison with future metrics, tests will be made with 70/15/15 and 50/25/25 (train on 2022, validate on the first half of 2023, test on the second half of 2023)
- **Decision:** We will keep three separate dataset roles throughout the workflow: Training, Validation and Testing.

  After discussion with the professor and searching on this matter, two data leakage-safe validation strategies will be tested:
  1. **Expanding-window (rolling-origin) validation:** each fold trains on an earlier period and validates on the immediately following period. The training window grows for each fold, allowing the model to use all history available at that point in time.
  2. **Blocked time-series validation:** the data is divided into consecutive, non-overlapping time blocks. Each fold uses earlier block(s) for training and a later block for validation, without shuffling observations across time.
- **How and why:**
  - All folds must preserve chronological order: training observations always precede validation observations.
  - Splits must be made on complete calendar dates so flights from one day cannot appear in more than one partition.
  - The target must not be stratified across folds. Different class proportions between periods are a property of the data and should remain visible during evaluation.
  - The test split is fixed, it being the last 15% of the dataset. This way, as a starting point,there is one less variable to work with and figure out if it is decisive in the results of model training. This was also discussed with the professor.
- **Trade-offs:**
  - Fixed-window blocked validation gives comparable training/validation periods within each fold, but may use less history than is available in later periods.
  - Expanding-window validation reflects the production scenario and uses all history available at each fold, but later folds contain more training data and are not fully independent.
- **References:**
  - https://towardsdatascience.com/reduce-bias-in-time-series-cross-validation-with-blocked-split-4ecbfc88f5a4/ (blocked time-series validation)
  - https://medium.com/@soumyachess1496/cross-validation-in-time-series-566ae4981ce4 (time-series cross-validation)
  - https://scikit-learn.org/stable/modules/cross_validation.html#time-series-split (TimeSeriesSplit)
- **Discussion with the team:** 
  - Is it better to leave the test split fixed? Or would it be better to also change it with each fold and/or time block? In the first fold, the validation is bigger than the train, is this a problem?
  - Should we have def dataset_blocked_time_series_splits and def dataset_expanding_window_splits or just one def for the two? The only thing that chages between them is the code from boundaries = [] until the return of the function
- **Owner:** Miguel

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
## D-011: Cost-based decision rule (2026-10-29)
- **Context:** A model gives a probability for each class, and a rule turns them into one prediction. Until now the rule was argmax (the most probable class) on models trained with `class_weight: balanced`. Balancing weights each class by the inverse of its share (79% / 14% / 7%), which amounts to treating a missed severe delay as ~11× worse than a false alarm. For a passenger it is the other way round: a false delay alert can make them arrive late and miss a flight that left on time, while a missed delay mostly costs waiting time. We want the model to predict a delay only with real evidence.
- **Decision:**
  - **Bayes decision rule:** predict the class with the lowest expected cost, `argmin_j Σ_k C[j,k] · p(k|x)`, where `C[j,k]` is the cost of predicting `j` when the truth is `k`. Configured in the `decision` block of `configs/train.yaml` (`rule: min_cost`; `argmax` is kept to compare with older runs).
  - **Cost matrix** (rows predicted, columns true, order `on_time`, `moderate_delay`, `severe_delay`): `[[0, 1, 2], [3, 0, 1], [4, 1, 0]]`. False alarms cost 3 (moderate) and 4 (severe); missed delays cost 1 (moderate) and 2 (severe); mixing up the two delay classes costs 1. The numbers are a first choice for the first experiments and are set by reasoning about the cost, not tuned to improve a metric (otherwise the argument is circular).
  - **No `class_weight`:** the costs are expressed once, in the matrix. Balanced weights would distort the probabilities the rule relies on. They can still be tried as an override (`models.lgbm.class_weight=balanced`).
  - **Saved with the model:** the pipeline is wrapped in `DecisionClassifier` (`src/training/decision.py`) and registered as one model, so the API applies the same rule as training.
  - **Metrics:** `expected_cost` = the average cost per flight under the matrix (Σ confusion count × cost / number of flights). It is always computed with the configured matrix, whatever the rule, so runs stay comparable. `log_loss` measures how trustworthy the probabilities are, since the rule depends on them.
  - **Proposed main metric:** `expected_cost` (lower is better) for model selection and promotion, with `macro_f1` and per-class precision/recall kept for reference. Reference point: always predicting `on_time` costs ≈ 0.28 (0.14 × 1 + 0.07 × 2).
- **Why:** The rule makes the cost of each mistake explicit and versioned, keeps the ordering of the classes (severe vs on_time is worse than severe vs moderate), and lets one trained model work at any trade-off by changing the matrix rather than retraining. Macro-F1 treats every mistake alike and rewards predicting more delays, which is the opposite of what we want.
- **Trade-off:** Fewer delays are predicted, so delay recall and probably `macro_f1` drop: the rule moves along the model's precision/recall trade-off and does not make the model better. Better features are what improve the model itself.
- **Status:** Open to discussion with the team; the cost values and the main metric may change after the first experiments.
- **Owner:** Lucas

## D-012: Build once in CI, deliver the same image from our own registry (2026-11-10)
- **Context:** CI built both images only to check that the Dockerfiles work, under a fixed `:ci` tag that every run (pull requests included) overwrote and then pruned. Nothing ran those images, and a later stage that reused `:ci` could not know which commit it held. Rebuilding in each stage would give a different artifact from the one CI tested.
- **Decision:**
  - **Build once, deliver that image:** on a push to `main`, after lint and tests, CI builds both images, smoke-tests them and pushes them tagged with the commit sha (`flight-api:<sha>`, `flight-train:<sha>`, plus `:main` for the latest). Pull requests build and smoke-test but push nothing. `train.yml` and the deploy stage pull these images and never rebuild them; a commit whose CI run failed has no image, so it cannot be trained or deployed.
  - **Smoke tests on the images:** pytest runs in the runner's environment, so CI also starts the API image and checks `/health` and one `/classify` (`scripts/smoke_test_api.sh`), imports LightGBM/MLflow/scikit-learn inside it, and runs the training entrypoint with `--help`. This catches what host tests cannot, such as a missing system library (`libgomp1`) or dependency group.
  - **Our own registry on VM1:** the official `registry` image (pinned `3.0.0`) in `deploy/vm1/docker-compose.yml`, on port 5001 (MLflow uses 5000), bound to VM1's localhost for now. Docker trusts `localhost` registries without TLS, so the VM1 runner pushes and pulls with no extra setup.
  - **Runner labels:** VM1's runner has the `vm1` label and the workflows use `runs-on: [self-hosted, vm1]`, so jobs keep landing on VM1 once a second runner (VM2) exists.
- **Why (own registry instead of GHCR):** the repository is private, and GitHub's free package storage is small compared with our images (MLflow + LightGBM, around 1 GB each, two per commit on `main`). The images stay inside the DEI network, pulls are local and fast, and nothing depends on GitHub's limits or availability. It is one more service in the VM1 compose file, run like MLflow.
- **Next (VM2):** the registry will be exposed on VM1's internal address over HTTPS (self-signed certificate trusted by VM2's Docker) with a login (htpasswd), since Docker allows login only over TLS and an open registry would let anyone on the DEI network push images. A deploy-only runner on VM2 (label `vm2`) will pull and start the API, instead of SSH from VM1: no keys between the VMs, every step visible in GitHub Actions, and VM2 still runs no builds or training (D-010).
- **Trade-off:** the registry never deletes images by itself, and every commit on `main` adds two. Deletion is enabled (`REGISTRY_STORAGE_DELETE_ENABLED`) so a cleanup job can later keep the last N versions plus the deployed one and run `garbage-collect`. Training a branch that is not on `main` now needs a merge first.
- **Owner:** Lucas

## D-013: Prediction log (2026-11-09)
- **Context:** Labels arrive only after each evaluation round, when the professor releases them. To monitor the model we must keep, for every flight we answered, what we received and what we predicted, so it can later be joined with its label. Prometheus keeps only aggregated time series, not individual flights.
- **Decision:**
  - The API writes **one JSON line per flight** (JSONL) with: the **raw record as received**, including columns the schema ignores (e.g. `OP_CARRIER_FL_NUM`, `TAIL_NUM`, needed for the join), `request_id`, the flight's index in the batch, `served_at`, `model_version` and `run_id`, `source` (`model` or `fallback`), the predicted class and, when the model provides them, the class probabilities (mapped by the model's `classes_`, not by position).
  - **Update (2026-12-05):** `request_id` now uses the leaderboard's request identifier, and prediction, rejection and label records include `mode` (`live` or `sandbox`). Files are separated by mode so sandbox traffic cannot be accidentally included in live monitoring.
  - **Update (2026-12-05):** `POST /labels` writes one JSON line per outcome with the matching `request_id`, `mode`, index, true class label and raw post-flight outcome. The index preserves the pairing between labels and flights in the original batch.
  - The raw body is captured separately; the schema keeps `extra="ignore"`, so validation does not change.
  - Plain text files on a VM2 volume, one file per day and per worker (no write conflicts between Uvicorn workers). Rejected requests (422) go to a separate file.
  - The line is written **after** the response is built. A logging failure never breaks a prediction; it is counted as a metric instead (D-014) and alerted on (D-017).
  - Analysis windows use the flight's `FL_DATE`, not `served_at`.
  - Join with labels on `FL_DATE + OP_UNIQUE_CARRIER + OP_CARRIER_FL_NUM + ORIGIN`; if the flight number is missing, on `FL_DATE + OP_UNIQUE_CARRIER + ORIGIN + DEST + CRS_DEP_TIME`.
- **Why:** JSONL is append-only, needs no database, and is read directly by pandas in the monitoring job. Logging the raw record (not only the 12 features) keeps the join key and lets us study columns the current model does not use. Writing after the response keeps logging off the latency path.
- **Alternatives rejected:** A database (one more service to run and back up for an append-only log); logging only the validated features (loses the flight number, so the join becomes ambiguous).
- **Trade-off:** Files grow without limit and need rotation or cleanup; logging the raw record stores more than the model needs.
- **Update (2026-12-05):** Implemented in `src/api` and validated with tests and VM3 smoke checks. The professor's leaderboard site has since confirmed the endpoint is working.
- **Owner:** Bernardo (Area D)

## D-014: What we measure (2026-11-09)
- **Context:** Two different questions: is the **service** healthy (does the API answer, fast and without errors)? and is the **model** healthy (are its predictions still right)? The first can be answered in real time; the second only after labels arrive.
- **Decision:**
  - **Service metrics** (exposed to Prometheus, real time): requests and flights served, latency, 422 and 500 errors, batch size, predictions served by the fallback, share of each predicted class, log write failures.
  - **Model metrics** (computed when labels arrive, after the join of D-013): the team's main metric, with `src/training/evaluate.py` so that numbers match training. Today that is `macro_f1`; if the cost-sensitive rule (D-011) is accepted, `expected_cost` too. We also report per-class precision and recall, with attention to `severe_delay`.
- **Why:** Reusing the training metric code avoids two implementations giving different numbers for the "same" metric. Per-class numbers matter because a drop in `severe_delay` recall can hide inside a stable macro average.
- **Status:** The main metric follows the team's choice.
- **Owner:** Bernardo (Area D)

## D-015: Drift detection (2026-11-09)
- **Context:** Between label releases, drift is the only signal about the model. Every drift check compares a **reference** with a **current window**, using a **distance** and a **threshold**.
- **Decision:**
  - **Distance:** Population Stability Index (PSI) on 10 of the 12 model features (all but `MONTH` and `DAY_OF_MONTH`, see Reference): `PSI = Σ (cur − ref) · ln(cur / ref)`, with empty bins replaced by a small epsilon.
  - **Distributions:** share per value for categoricals and calendar features; hour of day (`hhmm // 100 % 24`) for `CRS_DEP_TIME` and `CRS_ARR_TIME`; bins from the reference deciles (open-ended outer bins) for `DISTANCE` and `CRS_ELAPSED_TIME`. Bins come from the reference only, so both sides are cut the same way (`notebooks/02_drift_exploration.ipynb`).
  - **Reference:** computed from the training data and logged as an MLflow artifact with each model version, so each served model is compared with the data it learned from. One reference for the **whole training period**, not one per calendar month. `MONTH` and `DAY_OF_MONTH` are left out of the drift check: in a monthly window their distribution is set by the calendar (every flight has the same `MONTH`, months without a 31st lack that day), so against the whole year they alarm every month (`MONTH` above 8, `DAY_OF_MONTH` up to 0.45) without saying anything about the flights. The model still uses both. For the other 10 features, a same-month reference changes the PSI by at most 0.012 (except the carrier, above 0.1 with both), so it would cost twelve references per model for no gain (`notebooks/02_drift_exploration.ipynb`, question 2).
  - **Window:** the last **7 whole flight dates** (`FL_DATE`, about 120,000 flights), sliding one date at a time: a new window each time a flight date is complete, about every 9.5 hours of production. The leaderboard replays 2024 flight by flight date, in order of scheduled departure, so a window cut by production time (the last hours) would only hold some departure hours and show drift in `CRS_DEP_TIME` that is just the replay order. On 2023, a 1-date window alarms on normal data (`DAY_OF_WEEK` in every window, since a date has a single weekday; the carrier in 4.9% of them), while 7 dates never reach 0.1 (carrier at most 0.077, `DAY_OF_WEEK` at most 0.038). A date the logs only hold in part is left out: in the live logs, a date with missing requests gave `CRS_DEP_TIME` up to 0.171 against 0.003 for complete ones. Cost: a change lasting a single date is diluted to 1/7 (`notebooks/03_live_logs.ipynb`, questions 2 and 4).
  - **Prediction drift:** PSI of the predicted class shares, with the **served model's own predicted shares on the test period** as reference (not the true class shares: a cost-sensitive rule predicts fewer delays by design, which would look like permanent drift).
  - **Unseen categories:** for the 5 categoricals (`OP_UNIQUE_CARRIER`, `ORIGIN`, `DEST`, `ORIGIN_STATE_ABR`, `DEST_STATE_ABR`), the share of flights whose value never appeared in training, as a separate metric (PSI does not show a new airport clearly: one with 0.01% of flights sits at the PSI epsilon). `warning` at 0.1% of the window's flights (about 120 in a 7-date window), `critical` at 1% (about the size of the smallest carrier); below 0.1% no alert, but the dashboard lists the new values. New values are rare: nothing in 2023 was missing from 2022, and a reference covering only half a year makes two small airports look new (at most 0.012% of flights) (`notebooks/02_drift_exploration.ipynb`, question 3).
  - **Thresholds:** 0.1 (moderate change, `warning`) and 0.25 (large change, `critical`), the usual values from credit scoring, checked against our data: comparing each month of 2022 with the same month of 2023, every feature stays below 0.025, so normal year-to-year change does not reach 0.1. The one real change in that period, two regional carriers (3% of flights) that stop appearing in 2023, gives a carrier PSI of 0.13 to 0.20, a `warning` (`notebooks/02_drift_exploration.ipynb`, question 1).
- **Why PSI and not a statistical test (KS, chi-square):** with hundreds of thousands of flights per window, a test calls any tiny difference "significant". PSI measures how big the change is, which is what decides an alert.
- **Trade-off:** PSI is noisy for small samples (relevant for subgroups, D-016) and depends on the binning.
- **Status:** Thresholds (question 1), reference (question 2) and unseen-category limits (question 3) checked with 2022–2023. Window checked with 2023 and the live logs of 05–07/12/2026, which also had no null feature and no unseen value (`notebooks/03_live_logs.ipynb`, question 3).
- **Owner:** Bernardo (Area D)

## D-016: Subgroup monitoring (2026-11-09)
- **Context:** The overall metric is an average: a sharp drop in one airline or one airport (e.g. a carrier's operational collapse) barely moves it. The project asks for performance per carrier and per origin airport.
- **Decision:**
  - When labels arrive, the D-014 metrics are also computed per `OP_UNIQUE_CARRIER` and per `ORIGIN` (the `monitoring_groups` in `configs/allowed_columns.yaml`).
  - Each subgroup is compared with **its own baseline**: the served model's metric for that subgroup on the test period, logged with the model version in MLflow.
  - A subgroup is evaluated only if it has at least **N = 200** flights in the window (about 7 a day). Smaller groups are shown in the dashboard but cannot raise alerts. Every carrier is far above it (the smallest has about 5,000 flights a month); for airports, N = 200 keeps 182 of 348 airports and 98% of the flights in a typical month. Below 200 flights an airport's monthly delay rate swings by 11 to 24 percentage points, mostly by chance; from 200 up it swings about 10, close to the 8-9 points that large airports show for real reasons (`notebooks/02_drift_exploration.ipynb`, question 5).
  - Grafana shows a ranking of the subgroups that dropped the most.
- **Why:** Some airports are naturally harder. Comparing them with the overall metric would flag them forever; comparing each with itself flags only change. The minimum size avoids alerts caused by a handful of unusual flights.
- **Alternatives rejected:** Merging small groups into "other" (mixes unrelated airports and dilutes a real drop).
- **Status:** N checked with 2022–2023 (question 5), using the delay rate as a stand-in for the model metric; a metric that weighs `severe_delay` swings more, so 200 is a floor to revisit once real predictions are logged.
- **Owner:** Bernardo (Area D)

## D-017: Alerts (2026-11-09)
- **Context:** D-013 to D-016 produce dozens of numbers. Alerts decide which of them call for attention. Alerts that fire too often get ignored, so each needs a justified threshold and a clear action.
- **Decision:**
  - **Two levels:** `warning` (look into it) and `critical` (act).
  - **Service** (real time, must hold for 5 minutes before firing, so short spikes are ignored): high 500 error rate, high p95 latency, predictions served by the fallback, log write failures, high 422 rate.
  - **Model without labels** (each drift window): feature or prediction PSI ≥ 0.1 → `warning`, ≥ 0.25 → `critical`; unseen category share ≥ 0.1% → `warning`, ≥ 1% → `critical` (D-015).
  - **Model with labels** (each label release): overall metric or a subgroup metric (with at least N flights) dropping more than a margin from its test baseline.
  - **Drift alone never triggers retraining.** It is an early warning to investigate. Retraining (bonus) is triggered only when the labels confirm that performance dropped.
  - Alert rules are **written in files in the repository** and loaded at startup ("alerts as code"), not created in the Grafana UI.
- **Why:** Drift says the data changed, not that the model got worse: more flights to Florida in December raise the PSI of `DEST`, but if the model handles them well, retraining is wasted work and may replace a good model with a worse one. Rules in git are reviewed in PRs and survive a rebuilt container.
- **Update (2026-12-09), limits and implementation:** the rules are `deploy/app/prometheus/alert_rules.yml`, evaluated by Prometheus on VM3 next to the API and the monitoring job (same compose project, D-022). They are unit-tested with `promtool test rules` in CI, and every alert carries the `action` to take. The limits come from `notebooks/04_alert_thresholds.ipynb`:
  - **Performance:** window macro-F1 more than **0.03** below the test baseline → `warning`, more than **0.05** → `critical`. On its test period, the champion's 104 windows of 7 dates were at most 0.02 below its whole-period score.
  - **Subgroups:** a carrier or airport (N ≥ 200) more than **0.08** below its own test score → `warning`. Healthy subgroups dropped at most 0.07, and with about 100 subgroups a percentile-based margin would keep one of them firing.
  - **Latency:** p95 of `/classify` above **2.5 s** over 30 minutes → `warning`. A request of 1,000 flights takes about 0.14 s.
  - **Service alerts look at the last hour and fire on any occurrence**, instead of "holding for 5 minutes". The leaderboard sends one request every 30 minutes, so a 5-minute rate is empty most of the time, and one failed request is 1,000 flights lost, not a spike. This covers a 5xx, a live flight answered by the fallback and a lost log line (`critical`), and a 422 on `/classify` (`warning`).
  - **Added:** API or job down, a monitoring round failing or late, `version_mismatch` (`critical`), and no live flight for 3 hours (`warning`: the leaderboard paused, or the API is unreachable from it).
  - Alerts are seen in Prometheus and on the Grafana dashboard (`deploy/app/grafana/`, also a file in the repository), both on VM3's localhost and reached over SSH like MLflow. Notifications (e.g. a Discord webhook) are not set up: they need a secret on VM3.
- **Update (2026-12-10, Lucas), performance that is always visible, and system metrics:** the first dashboard showed no macro-F1 with 126,000 labelled flights in the logs: the window needed exactly 7 dates with 99% of their labels, read from 4 days of files, and only from the served version, so every promotion would have emptied it for about 3 days. Now:
  - the performance window holds the last **1 to 7** dates with at least **95%** of their labels; the performance and subgroup alerts still wait for all 7, because their limits come from 7-date windows;
  - macro-F1, accuracy and the delay recalls are also published **per flight date**, for every model version in the last 14 days of logs, next to the share of flights on time (the accuracy of always answering `on_time`);
  - input drift uses every flight, whichever model answered it, so a promotion does not reset it; prediction drift still waits for 7 dates of the served model;
  - F1, precision and recall are published for the three classes (before, only some of them);
  - the VM's CPU, memory and disk are collected by `node-exporter`, a new container of the same compose project, and shown with the API's error rate and the memory and CPU of the API and the job. Alerts (`warning`): disk above 85%, memory above 90%, or these metrics missing;
  - the dashboard is built by `scripts/build_dashboard.py`, which writes the JSON Grafana reads: edit the script, run it and commit both. The model section shows only the model in production, against its own test score; comparing versions is *Holdout*'s job, on the same flights. Dates still waiting for labels are listed with the share they have;
  - the test baselines are always published, and `version_mismatch` alerts after 1 hour, since it is normal until a new model answers its first live request.
- **Status:** Implemented (2026-12-09), updated 2026-12-10.
- **Owner:** Bernardo (Area D)

## D-019: Train from a branch before merging (2026-11-25)
- **Context:** Under D-012 only commits on `main` got images, so `train.yml` could only train merged code. An experiment (e.g. the derived features of D-018) then had to be merged before we knew whether it helps, or run by hand on VM1 from a `git pull`, bypassing the image CI tested. The experiment's result is what should decide the merge, not come after it.
- **Decision:**
  - **Pull requests publish the training image:** CI on a PR to `main` pushes `flight-train:<head sha>` after lint, tests and the smoke tests pass. The API image is still published only from `main`: a branch can be trained, never deployed.
  - **Built from the branch's head commit:** on a PR GitHub's `github.sha` is a temporary merge of the branch into `main`. Lint and tests still run on that merge (they check the integration), but the images are built from and tagged with the head commit: the one `train.yml` is started on and that MLflow records as `git_commit`.
  - **Train any commit that has an image:** Actions → Train → Run workflow, on `main` or on a branch with an open PR.
  - **Only `main` registers:** `train.yml` reads the branch baked into the image (`GIT_BRANCH`, not the branch picked in the UI, since the `commit` input can name any sha) and passes `--no-register` (new in `train.py`) for any other branch. The run, its fold runs and its model are logged in MLflow as usual, tagged with the branch, but no version is created and `@challenger` doesn't move.
  - **So a branch can't be promoted:** aliases only point at registered versions, and only `main` runs register. The deploy stage will still check `git_branch == main` before deploying.
- **How we work with it:** open a PR (a draft while it is an experiment) → CI publishes its training image → run the experiments from Actions → compare the runs in MLflow (filter by `tags.git_branch`) and link them in the PR → merge if the numbers support it, close it if not. Closing a PR whose experiment didn't help is a normal outcome, and the PR keeps the record of why.
- **Why:** a PR is a proposal, and an ML proposal includes its numbers, so reviewers judge the code and the results together. The gate that matters is what may *serve* (only reviewed code on `main`), not what may *train*.
- **Trade-off:** every push to a PR adds a ~1 GB image to the registry on VM1. This makes the cleanup job of D-012 more urgent; PR images can be deleted once their PR is closed or merged. A branch run's image is the branch alone: if `main` moved after the push, it differs from what the tests ran on until the branch is updated.
- **Owner:** Lucas

## D-020: Bootstrap leaderboard API on VM3 with transferred artifacts (2026-12-05)
- **Context:** The existing API container on VM3 served port 8000 but had no model mounted and used the heuristic fallback. The leaderboard contract requires `/classify` and `/labels`, with the API available on port 8080. The VM1 registry was bound to localhost and could not be reached by VM3, so the registry-based delivery described in D-012 was not available for this deployment.
- **Decision:**
  - Build the API image locally as `flight-api:leaderboard-contract`, export it with `docker save`, and transfer the archive to VM3 (`10.17.0.233`) over SCP. Load it there with `docker load`; do not rebuild the image on VM3.
  - Export the `flight-delay` champion model (version 9 at deployment time) from MLflow on VM1 (`10.17.0.150`), include `.model_version`, archive it, and transfer it to VM3 using `scp -3` through the operator's workstation.
  - Deploy `deploy/vm3/docker-compose.yml` on VM3. It mounts `/opt/flight-delay-mlops/model` read-only at `/app/artifacts/model`, persists logs under `/opt/flight-delay-mlops/logs`, and publishes container port 8000 as host port 8080.
  - Run the new `flight-api-leaderboard` container alongside the existing port-8000 service during validation; the Compose configuration uses `pull_policy: never` and a distinct container name.
- **Why:** This enables the leaderboard API and its champion model to be deployed without exposing VM1's local-only registry or interrupting the existing service.
- **Trade-off:** This manual transfer was only a bootstrap to get the leaderboard endpoint running; it is not the intended process for future releases. It depends on an operator, SCP, and a workstation, so updates can be missed or deployed inconsistently.
- **Future implementation (TODO):** Automate image build, test, publication and deployment, and automate delivery of the promoted MLflow model to VM3. Use a secure registry reachable by VM3 or a deploy-only runner on VM3; pin and verify artifact versions, run health/contract checks after deployment, and provide a rollback path. Do not expose an unauthenticated registry to make this work.
- **Status:** Deployed on VM3. `/health` confirmed `model_loaded: true` and model version `9`; smoke requests to `/classify` and `/labels` returned HTTP 200. The professor's leaderboard site has since confirmed the endpoint is working.
- **Owner:** Miguel

## D-021: Raw data versioned with DVC on VM1 (2026-12-08)
- **Context:** The 24 monthly CSVs (4.2 GB) live only on VM1 (`/opt/flight-delay-mlops/data/raw`), where all training runs (D-010). Nothing in git said which data a commit was meant to train on: a month added or replaced on VM1 changed the next run's split without any review, and the `data_version` tag (a hash of file names and sizes) only showed it after the fact. Continuous training will add months (2024 labels from `/labels`), so data changes must be deliberate and traceable.
- **Decision:**
  - `data/raw` is tracked with DVC 3.67.1. Git holds only `data/raw.dvc` (the md5 of the folder, its file count and size) and `.dvc/config`; the CSVs stay out of git.
  - Everything runs on VM1, and laptops need neither DVC nor the data. The cache is `/opt/flight-delay-dvc-cache`, hardlinked to the CSVs so they are one copy on disk; the remote is `/opt/flight-delay-dvc-store`, a real second copy. Both belong to the `mlops` group (`cache.shared = group`).
  - `train.yml` checks that VM1's data is the version the commit records before it trains: the md5 in the commit's `data/raw.dvc` must equal the one in VM1's clone, and the file count and total size of `data/raw` must match. It then passes `DATA_VERSION=dvc-<md5>` into the container, which `tracking.py` records as the `data_version` tag. Commits from before DVC are trained unchecked, with the old tag.
  - VM1's clone stays on `main`, so its `data/raw.dvc` is the one `main` trains with. Nothing is committed there: VM1's GitHub key is read-only, and the clone is the operations copy (compose files, `deploy/vm1/.env`, the data), not a place to develop.
  - **Adding data** (or replacing a month: `rm` the old file first, since tracked files are read-only):
    ```bash
    # VM1
    cd /opt/flight-delay-mlops && git checkout main && git pull
    cp ~/ontime_2024_01.csv data/raw/
    dvc add data/raw && dvc push

    # laptop
    git checkout main && git pull && git checkout -b data/2024-01
    scp vm1-mlflow:/opt/flight-delay-mlops/data/raw.dvc data/raw.dvc
    git commit -m "data: add 2024-01" data/raw.dvc && git push -u origin data/2024-01
    # PR, merge, then on VM1: git checkout -- data/raw.dvc && git pull
    ```
    Between `dvc add` and the merge, VM1 holds data `main` does not record, so training `main` fails the data check on purpose: new data is only used once its PR is merged. The data branch itself can be trained (D-019). The old versions stay in the cache and the store, so `dvc checkout` can go back to any of them.
- **Why:** The data version is part of the commit, so a data change shows up in a PR diff and a run can be traced to the exact files it used. One DVC setup on VM1 matches where training already happens; an SSH or cloud remote would add credentials and VPN access for no gain. Fetching `data/raw.dvc` with `scp` keeps VM1's key read-only and needs no new workflow.
- **Alternatives rejected:** A write deploy key on VM1 to push data branches from there (anyone logged in as `admin` could push to the repo). A workflow on the VM1 runner that opens the data PR with `GITHUB_TOKEN`: no keys, but its PRs do not trigger CI, so the data branch gets no image and cannot be trained before merge. It becomes worth it once continuous training adds data automatically.
- **Trade-off:** The remote is on the same disk as the data, so it protects against deleting or overwriting files by mistake, not against losing VM1; an off-VM remote can be added later. CI compares VM1's `data/raw.dvc`, count and size, not the file contents: a CSV edited in place at the same size is not caught (the files are read-only hardlinks, so this takes deliberate effort). Training an older commit with a different data version needs `dvc checkout` on VM1 first, which changes the data for every later run until switched back.
- **Status:** Set up on VM1 on 2026-12-08; `dvc push` stored version `54c20b8e` (24 files, 4,470,271,046 bytes). VM1's root volume was also grown from 23 GB to 98 GB (`growpart`, `pvresize`, `lvextend`) to fit the store.
- **Owner:** Lucas

## D-022: Automated deploy of the champion to VM3 over SSH (2026-12-08)
- **Context:** The assignment requires the deployment of the inference service and its model artifacts to be automated through CI/CD. D-020 delivered the API on VM3 by hand (`docker save`, `scp -3` through a workstation) and listed automating it as a TODO. VM3 cannot reach VM1's MLflow or registry, which listen on VM1's localhost only (D-007, D-012), but VM1 can SSH to VM3. VM2 is not used.
- **Decision:**
  - A *Deploy* workflow (`.github/workflows/deploy.yml`) on the VM1 runner. It runs after every successful *Promote* (`workflow_run`), or by hand to ship a new API image with the same champion.
  - On VM1, where MLflow and the registry are local, it exports `@champion` as a folder the API serves without MLflow (`src/training/export.py`: the MLflow model plus `.model_version`), and sends VM3 the API image of the latest `main` commit with `docker save | ssh docker load`, only when VM3 does not have it yet.
  - On VM3, `deploy/app/deploy.sh` swaps the model folder, recreates the container (compose project `flight-api`, port 8080), and checks that `/health` reports the champion's version and that `/classify` answers (`scripts/smoke_test_api.sh`, sent as `sandbox` traffic so it never reaches live monitoring). If a check fails, it puts the previous model and image back and the workflow fails. `/opt/flight-delay-mlops/deployed.env` records what is live.
  - One SSH key, created on VM1 for the `github-runner` user. VM3 accepts it only for a `deploy` user in the `docker` group, and only from VM1's address (`from=` in `authorized_keys`). The key never leaves VM1 and is not a GitHub secret.
- **Why:** Everything the deploy needs is already on VM1, so one workflow on the existing runner does it; no registry is exposed and no image goes through GitHub. A runner on VM3 was the alternative: it needs a second runner and the image and model passed through GitHub artifacts (about 1 GB per image).
- **Trade-off:** Recreating the container leaves the API down for a few seconds per deploy. The deploy user can run any Docker command on VM3, which amounts to root there; it is limited to connections from VM1. A staging environment on VM2 was not built for time: the registry's `challenger` alias is the staging stage (D-006), and the post-deploy checks with rollback cover what a staging run would catch first.
- **One-time setup:**
  ```bash
  # VM3, as admin: the deploy user and the folders it manages
  sudo adduser --disabled-password --gecos "" deploy
  sudo usermod -aG docker deploy
  sudo chown -R deploy:deploy /opt/flight-delay-mlops/model
  sudo chgrp deploy /opt/flight-delay-mlops && sudo chmod g+w /opt/flight-delay-mlops

  # VM1, as the runner's user: the key, then accept VM3's host key once
  sudo -u github-runner ssh-keygen -t ed25519 -N "" -C "vm1-deploy" -f /home/github-runner/.ssh/deploy_vm3
  sudo cat /home/github-runner/.ssh/deploy_vm3.pub      # copy this line

  # VM3, as admin: allow that key for deploy, from VM1 only. The quotes around the address are
  # required: without them sshd ignores the whole line and asks for a password. The quoted
  # heredoc keeps them when the line is pasted.
  sudo -u deploy mkdir -p -m 700 /home/deploy/.ssh
  sudo -u deploy tee -a /home/deploy/.ssh/authorized_keys > /dev/null <<'EOF'
  from="10.17.0.150" <the line copied above>
  EOF
  sudo chmod 600 /home/deploy/.ssh/authorized_keys
  sudo cat /home/deploy/.ssh/authorized_keys          # check the quotes are there

  # VM1: first connection, as the runner's user
  sudo -u github-runner ssh -i /home/github-runner/.ssh/deploy_vm3 deploy@10.17.0.233 docker ps
  ```
- **Update (2026-12-08), monitoring in the same deploy:** the monitoring job (D-015 to D-017, `src/monitoring/job.py`) runs on VM3 next to the API and needs the served model's two files. So that they always belong to the model being served:
  - CI builds, smoke-tests and publishes `flight-monitor:<sha>` with the other two images (D-012).
  - *Holdout* logs the version's drift reference (`src/monitoring/reference.py`) before testing it, so every `challenger` has both files.
  - *Deploy* also exports the champion's monitoring files (`src/monitoring/bundle.py`) and sends the monitoring image. `deploy.sh` swaps `model/` and `monitoring/` together, recreates both containers, checks that the job's `/metrics` reports the champion's version, and rolls back both on failure.
  - If a deploy started by *Promote* fails, `@champion` is moved back to the version it replaced (`promote.py --rollback`, from the `previous_champion` tag), so MLflow never names a champion that VM3 does not serve. A manual redeploy never moves the alias.
  - One more setup line on VM3: `sudo mkdir -p /opt/flight-delay-mlops/monitoring && sudo chown -R deploy:deploy /opt/flight-delay-mlops/monitoring`.
- **Status:** Deployed on 2026-12-08 (commit `1a4478b`): `/health` reports v9, the monitor has v9's files and read 134,000 live flights in its first round, and `deployed.env` records the release. The D-020 container was replaced by the `flight-api` compose project.
- **Owner:** Lucas

## D-023: Staging on VM2 for the infrastructure, not the model (2026-12-09)
- **Context:** Since D-022 every deploy is automated, but it has only one target: VM3, which answers the leaderboard. A change to the deploy (`deploy.sh`, the compose file, a new container) and above all the rollback could only be tried there. The rollback only runs when something has already gone wrong, so a bug in it would show up at the worst moment, on the production server.
- **Decision:**
  - **VM2 is staging, VM3 production, the same deploy for both.** `deploy.yml` takes a target: `staging` deploys `@challenger` to VM2 and runs after every successful *Holdout*; `production` deploys `@champion` to VM3 and runs after *Promote*. Same images, same `deploy.sh`, compose file and checks, same paths. The registry aliases become real environments: `challenger` = Staging, `champion` = Production.
  - **Promote requires a passed staging deploy.** A successful staging deploy tags the version `staging_deploy=<API image>`; a failed one removes the tag. `promote_challenger` refuses a challenger without it, so a model that does not load or answer, or that does not work with the current API image, is stopped on VM2.
  - **Production only gets a commit that passed staging** (2026-12-11). A successful staging deploy moves the registry tag `flight-train:staged` to its commit, and the production deploy uses that commit for the images and for the files of `deploy/app/`, even if `main` has newer ones. Before, production took the latest `main`, tested on VM2 or not.
  - **Rollbacks are tested on purpose.** A manual run with `break_model` (staging only) empties the model files before upload: the API falls back to the heuristic, `/health` no longer reports the version, and `deploy.sh` must restore the previous model and images. The run fails, as it should, and shows the recovery. It leaves the version's staging tag as it was.
- **Setup on VM2:** the D-022 block with VM2 in place of VM3 (the `deploy` user in the `docker` group, `/opt/flight-delay-mlops/{model,monitoring,logs,deploy}` owned by `deploy`, the same public key from VM1 with `from="10.17.0.150"`), Docker with the compose plugin, and VM2's address (`10.17.0.252`) in `deploy.yml`. The first staging deploy has nothing to roll back to: if it fails, `deploy.sh` stops the new containers.
- **Owner:** Lucas

## D-024: Continuous training when performance drops (2026-12-11)
- **Context:** D-017 says when to retrain (a performance drop confirmed by the labels) but a person had to notice it and do it. The live labels are the only newer data we have: about 180,000 flights on 11 dates of February 2024, against 13.3 million in `data/raw`.
- **Decision:** the `Retrain` workflow checks production every 6 hours and, when needed, goes from the live logs to a new `challenger` without anyone.
  - **Trigger** (`src/training/trigger.py`): macro-F1 of the last 7 labelled dates more than **0.03** below the champion's test score, read from the monitoring job on VM3. Not accuracy, which mostly follows how many flights were on time (70% on 17 Feb, 88% on 21 Feb), and not drift (D-017). The critical alert's 0.05 comes too late for v15: 0.359 - 0.05 is what a model that always answers `on_time` scores live (0.308).
  - **Live data** (`src/training/live.py`): flights and labels from VM3's logs are joined and checked (missing values, times, distance, labels, dates already in `data/raw`). Up to 1% broken rows are dropped, more stop the run. The result is versioned with DVC in the cache and store of D-021. Nothing is committed: `live.dvc` is attached to the MLflow run and the `data_version` tag is `dvc-<raw>+live-<live>`.
  - **Split:** the test is the **5 newest dates** with at least 95% of their labels. Flights arrive in order of departure, so a half-received date is mostly morning flights. Training takes all of 2022-2023 plus every labelled live flight before the test. At the next retraining the test dates move into training. The model is never trained again on its test dates before it is deployed.
  - **Same settings** (`src/training/retrain.py`): features, params, seed and cost matrix come from the `train.yaml` artifact of the champion's MLflow run, so only the data changes. No folds, since there is nothing to choose: one fit.
  - **Weight 5:** a live flight counts as 5 older ones, about 3% of the training weight. It is a starting value, **not tuned**. A large weight would not add information, only teach the model the weather of a few days.
  - **Fair comparison:** *Holdout* now also scores the champion, on the same flights, and shows both side by side. Each comparison is a run in the `flight-delay-holdout` experiment; the champion's own test score, the baseline of the monitoring, is not touched. If the champion trained on a candidate's test days, both are scored on the newest live dates instead.
  - **What stays the same:** a tested model becomes `challenger` and goes to staging, better or not, and **Promote is a person's decision** (D-006). Staging tests the infrastructure (D-023).
  - **No loops:** after a retraining, the next one waits for 5 new labelled dates.
- **Why:** the champion stops at 12 Sep 2023, so a retraining adds 2 million flights of late 2023 besides the live ones. Comparing on the same days matters because some weeks are harder than others: a score from 2023 and one from February 2024 say nothing about which model is better.
- **How it is tested:** (1) with production's real score, nothing should start; (2) with a simulated drop on VM2, the check should say "retrain", but staging never starts one; (3) the `force` button runs the whole process by hand, on production's data.
- **Trade-offs:** five dates are a small test, so a small difference may be luck: the table shows macro-F1 per date for that reason. The live dates are a few weeks of one month. The 0.03 margin comes from v9's healthy windows (`notebooks/04_alert_thresholds.ipynb`) and has to be checked for v15.
- **Owner:** Lucas
