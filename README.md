# flight-delay-mlops
One paragraph: what the project does.

## Quickstart
1. Setup (environment, dependencies)
2. Get the data
3. Train (one command)
4. Run the API locally (one command)
5. Run tests

## Project structure
Short tree with one line per folder.

## Architecture
Diagram or short list: VM1 (MLflow), VM2 (API + monitoring), CI/CD flow.

## Working agreements
Git flow, commit style, PR rules, definition of done.

## Team and ownership
Who owns which area.

## Offline historical-feature experiments

`src.training.history_experiment` compares one historical feature variant at a time using the
expanding folds from `configs/train.yaml`. It keeps `ARR_DELAY` only to calculate past statistics;
for a flight on date D, no outcome from D or a later date is used. It tests the signed mean arrival
delay and the rates of delays of at least 15 and 60 minutes, grouped by origin, destination, or
carrier over all prior dates, the previous 7 days, or the previous 30 days. Sparse groups are
smoothed toward the overall historical statistic (20 virtual flights by default).

### Run the experiments on VM1

The recommended route is to use the **Train** GitHub Actions workflow. Its self-hosted runner runs
on VM1, where the Docker registry, flight data, and MLflow server are available. You do not need to
SSH into VM1 or merge the experiment branch into `main`.

1. Commit and push the changes to your feature branch.
2. Open a PR from that branch to `main`. The CI workflow tests the branch and, when CI passes,
   publishes a training image tagged with the PR head commit.
3. In GitHub, open **Actions → Train → Run workflow**. Select your PR branch in the branch selector,
   choose **history** for `mode`, and select one `history_variant`. Start with `baseline`,
   `origin-7d`, and `carrier-7d` as separate workflow runs.
4. Keep `history_overrides` identical for each run. Its default is
   `models.lgbm.class_weight=balanced decision.rule=argmax`, matching the intended Macro-F1 comparison.
5. After each run completes, compare the parent run's mean `macro_f1` in MLflow. The workflow summary
   also shows the variant and final Macro-F1. Each parent run contains three temporal fold runs.

The workflow pulls the image for the selected branch commit and checks that VM1 has the matching
data version before running. Wait for the PR's CI image-build job to pass before starting the
experiment. The history mode always calls `src.training.history_experiment`, which logs metrics but
does not log or register a model; **do not choose the normal `train` mode** for this comparison.
These experiment models are research-only and are not usable by the API yet, because serving does
not currently create the historical features.