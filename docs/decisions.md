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
- **Owner:** Lucas

## D-003: Web framework for model serving (2026-10-14)
- **Context:** The project needs a containerized REST API with a `POST /classify` endpoint for batches of BTS records, strict input validation and clear errors for malformed payloads.
- **Decision:** **FastAPI**, with Uvicorn and Pydantic, instead of Flask.
- **Why:**
  - Pydantic validates the input and returns structured errors, without manual checks for every field.
  - The Swagger UI (`/docs`) is generated automatically.
  - Uvicorn handles concurrent batch requests better than Flask's default server.
- **Trade-off:** The Pydantic schema must stay aligned with `configs/allowed_columns.yaml` (D-005).
- **Owner:** João

## D-004: Calendar features in the API (2026-10-16)
- **Context:** The model uses `MONTH`, `DAY_OF_WEEK` and `DAY_OF_MONTH`. A request may leave them out, or send values that contradict `FL_DATE`.
- **Decision:** The three fields are optional and `FL_DATE` is the single source of truth. Missing values are computed from it (BTS convention: 1 = Monday ... 7 = Sunday) and contradictory ones are replaced.
- **Why:** The API accepts full BTS records and minimal ones alike, and the model sees the same calendar values as in training.
- **Owner:** João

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
- **Context:** Every training run must be logged the same way, so runs can be compared and every model traced back to its code, data and config.
- **Decision, what a run logs** (experiment `flight-delay`, run name `<model>-<YYYYMMDD-HHMM>`):
  - **Params:** the model, its hyperparameters, `seed`, `features`, the decision rule and cost matrix (D-011), the split, and the first and last day of training, validation and test.
  - **Metrics:** `macro_f1` (main metric), `accuracy`, `expected_cost`, `log_loss`, and precision, recall and F1 per class. With folds (D-009), the run logs their mean, and each fold is a nested run with its own metrics.
  - **Artifacts:** the model with its signature, the config really used (`train.yaml`, overrides included) and the confusion matrix.
  - **Tags:** `git_commit`, `git_branch`, `author` and `data_version` (D-021, D-024).
- **Decision, from a run to production** (registered model `flight-delay`):
  1. **Register:** a run from `main` registers a version. A run from a branch does not (D-019). Registering moves no alias.
  2. **Test:** a person picks the best version on its fold metrics and runs *Holdout*. It scores the version on its test period, next to the champion on the same flights (D-024), and makes it `challenger`.
  3. **Staging:** the challenger is deployed to VM2 (D-023).
  4. **Promote:** a person compares both and runs *Promote*, which makes the challenger the `champion`, the version production serves. It refuses a version that was not tested or did not pass staging.
- **Why:** The classes are imbalanced (79% / 14% / 7%), so accuracy hides poor delay detection and macro-F1 does not. The folds choose the model and the test only confirms it, so the test does not become one more validation set.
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
- **Context:** The data must be split into training, validation (to choose the model) and test (a final check on flights never used before).
- **Decision:** Split by date, never at random. The last 15% of the days are the test. The rest is split into training and validation folds (D-009).
- **Why:** In production the model predicts future flights from past ones. A random split would train on the future and leak information from the same day.
- **References**
  - https://www.lightly.ai/blog/train-test-validation-split
  - https://developers.google.com/machine-learning/crash-course/overfitting/dividing-datasets
  - https://datature.io/glossary/dataset-splitting
- **Owner:** Miguel

## D-009: Time-series cross-validation (2026-10-21)
- **Context:** With a single validation period, the choice of model depends on that period. Random K-fold is not an option, since it would train on the future.
- **Decision:** **Expanding window with 3 folds** (`split` in `configs/train.yaml`): each fold trains on all the days before its validation block, so the training window grows. The final model is then trained on every day before the test.
  - Folds are cut on whole days and keep the order of time.
  - Classes are not stratified: different class shares between periods are part of the data.
- **Alternatives:** Blocked splits (each fold trains on one block only) and a fixed calendar split (2022 / first half of 2023 / second half of 2023) remain available for comparison. They use less history than production does.
- **Trade-off:** Later folds have more training data, so the folds are not independent.
- **References:**
  - https://towardsdatascience.com/reduce-bias-in-time-series-cross-validation-with-blocked-split-4ecbfc88f5a4/
  - https://medium.com/@soumyachess1496/cross-validation-in-time-series-566ae4981ce4
  - https://scikit-learn.org/stable/modules/cross_validation.html#time-series-split
- **Owner:** Miguel

## D-010: Self-hosted GitHub Actions runner on VM1 (2026-10-27)
- **Context:** The VMs are inside DEI's private network, unreachable from GitHub. Training on 24 months of data (4.5 GB) also exceeds GitHub's free runners.
- **Decision:** All workflows run on a self-hosted runner on VM1, as the `github-runner` user.
- **Why:**
  - The runner connects out to GitHub, so no port is opened to the internet.
  - The data, MLflow and the image registry are already on VM1, on its localhost.
  - Dependencies and Docker layers stay cached between runs, and no GitHub minutes are used.
  - Builds and training never take CPU or memory from the API, which runs on VM3.
- **Trade-off:** One runner means one job at a time, and VM1's disk needs pruning.
- **Owner:** João

## D-011: Cost-based decision rule (2026-10-29)
- **Context:** The model gives a probability per class, and a rule turns them into one prediction. Taking the most probable class almost always answers `on_time`, the largest class.
- **Decision:**
  - **Rule:** predict the class with the lowest expected cost, given the probabilities and a cost matrix.
  - **Cost matrix** (rows predicted, columns true, order `on_time`, `moderate_delay`, `severe_delay`): `[[0, 2, 4], [1, 0, 4], [1, 2, 0]]`. A missed delay costs more than a false alarm, and a missed severe delay costs the most.
  - **No `class_weight`:** the costs are set only once, in the matrix.
  - **Saved with the model** (`src/training/decision.py`), so the API decides exactly as training did.
- **Why this matrix:** The first one made false alarms more expensive, and the model missed almost all delays. This one finds more of them: higher macro-F1 for a small loss of accuracy.
- **Trade-off:** The rule chooses which mistakes to make; it does not make the model better. `expected_cost` only compares runs with the same matrix.
- **Owner:** Lucas

## D-012: Build once in CI, deliver the same image (2026-11-10)
- **Context:** Rebuilding an image in each stage would give a different one from the one CI tested.
- **Decision:**
  - On a push to `main`, after lint and tests, CI builds the API, training and monitoring images, smoke-tests them and publishes them with the commit as tag. Training and deploys pull these images and never rebuild. A commit whose CI failed has no image. Pull requests publish only the training image (D-019).
  - The images go to our own registry on VM1, bound to its localhost. VM2 and VM3 receive them over SSH (D-022).
- **Why our own registry:** The repository is private and GitHub's free storage is small for images of about 1 GB. Pulls are local and fast.
- **Trade-off:** The registry never deletes old images by itself.
- **Owner:** Lucas

## D-013: Prediction log (2026-11-09)
- **Context:** Labels arrive hours after the prediction. To score the model we must keep every flight we answered until its label comes. Prometheus keeps totals, not individual flights.
- **Decision:**
  - The API writes **one JSON line per flight**: the record as received, the request ID and the flight's position in it, the model version, who answered (`model` or `fallback`), the predicted class and the probabilities.
  - `POST /labels` writes one line per outcome. Predictions and labels are joined by **request ID and position**.
  - One file per day, process and mode (`live` or `sandbox`), on a volume of the VM, so tests never mix with live traffic. Rejected requests (422) go to their own file.
  - The line is written after the response is built. A failed write never breaks a prediction: it is counted and alerted on (D-017).
- **Why:** JSONL needs no database and pandas reads it directly. Keeping the whole record lets us study columns the model does not use.
- **Alternatives rejected:** A database, one more service for a log that only grows.
- **Trade-off:** The files grow without limit and need a cleanup some day.
- **Owner:** Bernardo

## D-014: What we measure (2026-11-09)
- **Context:** Is the **service** healthy (does the API answer, fast and without errors)? Is the **model** healthy (are its predictions right)? The first is known at once, the second only when labels arrive.
- **Decision:**
  - **Service:** requests by status, latency, flights answered by the model and by the fallback, predicted classes, labels received and lost log lines, plus the CPU, memory and disk of the VM.
  - **Model:** macro-F1, accuracy, and precision, recall and F1 per class, on live flights with their label, next to the champion's test scores.
- **Why:** The model metrics use the training code (`src/training/evaluate.py`), so the numbers match. Per-class numbers show a drop in severe delays that the average hides.
- **Owner:** Bernardo

## D-015: Drift detection (2026-11-09)
- **Context:** Until labels arrive, drift is the only signal about the model. Each check compares the live flights with a reference.
- **Decision:**
  - **Distance:** Population Stability Index (PSI) per feature: share per value for categories and the day of the week, per hour for times, per decile of the training data for distance and duration.
  - **Reference:** the flights the served model was trained on, saved with each version.
  - **Window:** the last **7 whole flight dates**. Flights arrive in order of departure, so a few hours would only show part of the day, and a single date has a single weekday.
  - **Thresholds:** 0.1 → `warning`, 0.25 → `critical`. Comparing each month of 2022 with the same month of 2023, normal change stays below 0.025.
  - **Not checked:** `MONTH` and `DAY_OF_MONTH`, which always differ from a whole year of training.
  - **Prediction drift:** PSI of the predicted classes against the model's own predictions on its test.
  - **Unseen values:** the share of flights with an airline, airport or state never seen in training. 0.1% → `warning`, 1% → `critical`.
- **Why PSI and not a statistical test:** With this many flights, a test calls any tiny difference significant. PSI measures how big the change is.
- **Trade-off:** A change lasting a single date is diluted in the window.
- **Checked in:** `notebooks/02_drift_exploration.ipynb` and `notebooks/03_live_logs.ipynb`.
- **Owner:** Bernardo

## D-016: Subgroup monitoring (2026-11-09)
- **Context:** A sharp drop in one airline or airport barely moves the overall score.
- **Decision:**
  - macro-F1 is also computed per airline and per origin airport, each compared with **its own test score**.
  - Only subgroups with at least **200 flights** in the window are scored: every airline and about 100 airports. Below that, the score moves mostly by chance (`notebooks/02_drift_exploration.ipynb`, question 5).
  - Grafana ranks the ones that dropped the most.
- **Why:** Some airports are naturally harder. Comparing each with itself shows only change.
- **Owner:** Bernardo

## D-017: Alerts (2026-11-09)
- **Context:** Alerts that fire too often get ignored, so each needs a justified limit and a clear action.
- **Decision:** two levels, `warning` (look into it) and `critical` (act):

  | Alert | Warning | Critical |
  |---|---|---|
  | macro-F1 of the last 7 labelled dates, below the test score by | 0.03 | 0.05 |
  | macro-F1 of an airline or airport, below its test score by | 0.08 | |
  | Feature or prediction PSI (D-015) | 0.1 | 0.25 |
  | Values never seen in training (D-015) | 0.1% | 1% |
  | API down, 5xx, fallback answers, lost log lines | | any in the last hour |
  | Rejected requests (422) | any in the last hour | |
  | p95 latency of `/classify` | 2.5 s | |
  | No live flight | 3 hours | |
  | Monitoring down or late | any | |
  | Monitoring files of another model version | | 1 hour |
  | Disk / memory of the VM | 85% / 90% | |

  - Service alerts fire on a single event, because each request carries 1,000 flights.
  - **Drift alone never triggers retraining:** it says the data changed, not that the model got worse. Only a performance drop confirmed by the labels does (D-024).
  - Performance is shown from the first date with 95% of its labels, but its alerts wait for 7 dates.
  - The rules (`deploy/app/prometheus/alert_rules.yml`) are in git and tested in CI. The dashboard is too: `scripts/build_dashboard.py` writes it. It shows only the model in production.
- **Why these limits:** Healthy weeks of the first champion (v9) dropped at most 0.02, and its subgroups 0.07 (`notebooks/04_alert_thresholds.ipynb`).
- **Trade-off:** Alerts appear in Grafana and Prometheus only: nobody is notified.
- **Owner:** Bernardo, Lucas

## D-018: History features, tried and not used (2026-11-25)
- **Context:** The model only uses what the request contains (D-002). Past delays could add signal.
- **Tried,** each in its own branch, never merged:
  - Lucas: past delay rates per route, airport and hour, and airline and airport, plus schedule padding, traffic and holidays.
  - Miguel: past average delay and delay rates per origin, destination and airline, over the last 7 days, 30 days or all history.
- **Decision:** Keep the 12 raw features. Neither version improved the scores, and both would make training and serving more complex.
- **Owner:** Lucas, Miguel

## D-019: Train from a branch before merging (2026-11-25)
- **Context:** An experiment had to be merged before we knew whether it helps. Its result should decide the merge, not come after it.
- **Decision:**
  - CI on a pull request publishes the training image of the branch, so *Train* can run on it.
  - A run from a branch is logged in MLflow but **never registered**, so it can't be tested, promoted or deployed. Only runs from `main` register.
- **How we work with it:** open a PR, train it, compare the runs in MLflow, and merge only if the numbers support it.
- **Trade-off:** Every push to a PR adds an image of about 1 GB to VM1's registry.
- **Owner:** Lucas

## D-020: First deploy to VM3 by hand (2026-12-05)
- **Context:** The leaderboard needed an API with a model on VM3, port 8080, before the deploy was automated.
- **Decision:** The image and the champion were copied to VM3 by hand, over SCP.
- **Status:** Replaced by the automated deploy (D-022).
- **Owner:** Miguel

## D-021: Raw data versioned with DVC on VM1 (2026-12-08)
- **Context:** The 24 monthly CSVs live only on VM1. Nothing in git said which data a commit was trained on.
- **Decision:**
  - `data/raw` is tracked with DVC. Git holds only `data/raw.dvc`; the CSVs, the cache and the store (a second copy) stay on VM1.
  - *Train* checks that VM1's data is the version the commit records, and saves it in the run's `data_version` tag.
  - Nothing is committed from VM1, whose GitHub key is read-only.
  - **Adding data:**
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
    Until that PR is merged, training `main` fails the check on purpose.
- **Why:** A data change shows up in a PR, and every run can be traced to the exact files it used.
- **Trade-off:** The store is on the same disk as the data: it protects against mistakes, not against losing VM1. The check compares the number of files and their size, not their content.
- **Owner:** Lucas

## D-022: Automated deploy over SSH (2026-12-08)
- **Context:** The deploy of the API and its model must be automated. VM3 cannot reach MLflow or the registry, which listen only on VM1's localhost, but VM1 can reach VM3 over SSH.
- **Decision:**
  - The *Deploy* workflow runs on VM1 after *Promote*, or by hand. It exports the champion from MLflow with its monitoring files, and sends them to VM3 with the images.
  - On VM3, `deploy/app/deploy.sh` replaces the model and its monitoring files together, restarts the containers and checks that `/health` reports the right version and `/classify` answers.
  - **Rollback:** if a check fails, the previous model and images are restored. If *Promote* started the deploy, `@champion` also goes back to the previous version.
  - One SSH key, kept on VM1, accepted only for the `deploy` user and only from VM1's address.
- **Why:** Everything needed is already on VM1. A second runner on VM3 would need the images and models passed through GitHub.
- **Trade-off:** The API is down for a few seconds per deploy. The `deploy` user can run any Docker command on VM3.
- **One-time setup:**
  ```bash
  # VM3, as admin: the deploy user and the folders it manages
  sudo adduser --disabled-password --gecos "" deploy
  sudo usermod -aG docker deploy
  sudo mkdir -p /opt/flight-delay-mlops/{model,monitoring}
  sudo chown -R deploy:deploy /opt/flight-delay-mlops/{model,monitoring}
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
- **Owner:** Lucas

## D-023: Staging on VM2 for the infrastructure, not the model (2026-12-09)
- **Context:** A change to the deploy, and above all the rollback, could only be tried on the server that answers the leaderboard.
- **Decision:**
  - **Same deploy, two targets:** staging puts `@challenger` on VM2 after *Holdout*; production puts `@champion` on VM3 after *Promote*. Same images, script and checks.
  - **Promote requires a passed staging deploy** of that model version.
  - **Production only gets a commit that passed staging**, even if `main` has newer ones. The registry tag `flight-train:staged` marks it.
  - **The rollback is tested on purpose:** `break_model` (staging only) sends a broken model, and the previous one must come back.
  - Staging does not compare models. That is *Holdout*'s job, on the same flights.
- **Setup on VM2:** the same as VM3 in D-022.
- **Owner:** Lucas

## D-024: Continuous training when performance drops (2026-12-11)
- **Context:** Retraining depended on someone noticing a performance drop. The labelled live flights are the only data newer than `data/raw`.
- **Decision:** the *Retrain* workflow checks production every 6 hours and, when needed, produces a new challenger.
  - **Trigger:** macro-F1 of the last 7 labelled dates more than **0.03** below the champion's test score. Not accuracy, which mostly follows how many flights were on time, and not drift (D-017).
  - **Live data:** the logs of VM3 are joined, checked and versioned with DVC on VM1. The version is saved in the MLflow run (`data_version` tag and `live.dvc`), not in git.
  - **Test:** the **5 newest dates** with at least 95% of their labels. Flights arrive in order of departure, so an incomplete date is mostly morning flights.
  - **Training:** all of 2022 and 2023, plus every labelled live flight before the test, each counting as **5** flights. The weight is a starting value, not tuned.
  - **Same settings** (`src/training/retrain.py`): features, params, seed and cost matrix come from the `train.yaml` artifact of the champion's MLflow run, so only the data changes.
  - **Fair comparison:** *Holdout* scores the champion on the same flights and shows both side by side, in the `flight-delay-holdout` experiment.
  - **Promote stays a person's decision** (D-006).
  - After a retraining, the next one waits for 5 new labelled dates.
- **Why the same flights:** Some weeks are harder than others, so scores from different periods don't compare.
- **How it is tested:** (1) with production's real score, nothing should start; (2) with a simulated drop on VM2, the check should say "retrain", but staging never starts one; (3) the `force` button runs the whole process by hand, on production's data.
- **Trade-off:** Five dates are a small test, so a small difference may be luck. The 0.03 limit comes from v9 (D-017).
- **Owner:** Lucas

## D-025: Human-approved promotion recommendation (2026-12-10)
- **Context:** A successful staging deploy proves the API can serve the challenger, but does not show whether it is a better model than the champion. Comparing scores from different test cohorts is misleading, and the final production decision must remain with a person.
- **Decision:** After a successful staging deploy and latency benchmark, `deploy.yml` runs `src.training.recommend_promotion` and adds its report to the GitHub Actions summary. It never changes MLflow aliases; the separate *Promote* workflow remains an explicit human action.
- **Comparison eligibility:** Both Holdout reports must exist and match on test period, DVC evaluation-data version, evaluated flight count and true class distribution. If any value is absent or different, the report says the models are not comparable and does not recommend promotion. Re-run Holdout on both versions against the same data when needed.
- **Initial recommendation gates:**

  | Criterion | Initial gate |
  |---|---|
  | Macro-F1 | Challenger is strictly higher |
  | Accuracy | No more than 0.05 (five percentage points) below champion |
  | `severe_delay` recall | Equal to or higher than champion |
  | Staging API p95 | Below 30 seconds for a batch of 1,000 flights |
  | Staging health and smoke checks | Must pass before the comparison runs |

- **Latency measurement:** `scripts/benchmark_api.sh` sends 100 sequential sandbox requests, each containing 1,000 valid sample records, to VM2 and calculates the nearest-rank p95. Each request has a 30-second timeout. The existing 2.5-second Prometheus warning (D-017) is a separate sustained production alert, not this initial promotion gate.
- **Trade-offs:** Strictly better macro-F1 can still be a small, noisy difference; this first rule does not use confidence intervals or a minimum margin. The 0.05 accuracy tolerance permits a decline of up to five percentage points. The recommendation is advisory and the person should review the per-class and subgroup metrics in the Holdout reports before promoting.
- **Update (2026-12-11):** The maximum accuracy decline was increased from 0.01 to 0.05 (five percentage points), while retaining the other gates.
- **Status:** Implemented; thresholds are an initial proposal to review with the team.
- **Owner:** Miguel
