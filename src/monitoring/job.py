"""The monitoring job: every 15 minutes, check the latest production flights and publish the numbers.

Each round:
1. reads the served model's two files (bundle.py) from MONITORING_DIR, again every round, so
   files replaced for a new champion are picked up without a restart;
2. reads the live logs of the last few days from PREDICTION_LOG_DIR and joins the labels (logs.py);
3. cuts the windows (windows.py) and computes the checks (checks.py): input drift on every flight,
   whichever model answered it, prediction drift and performance on the served version's flights,
   and the scores per flight date for every version in the logs;
4. sets the Prometheus gauges, served on /metrics (port 9105) for Prometheus to scrape (D-017).

If the logs come from a model version other than the files' version, nothing is compared with the
files and flight_monitor_version_mismatch is 1: a new model against an old model's files would give
wrong numbers. The scores per flight date need no file, so they are still published.

Drift is empty (NaN) until 7 dates exist. Performance starts with the first labeled date, and
flight_monitor_window_dates says how many dates it holds.

Usage (on VM3, in its own container next to the API; see deploy/app/docker-compose.yml):

    python -m src.monitoring.job

Settings from the environment: PREDICTION_LOG_DIR (default logs), MONITORING_DIR (default
data/monitoring/champion), MONITOR_PORT (9105), MONITOR_INTERVAL_SECONDS (900), MONITOR_LOG_DAYS (14).
"""

import json
import logging
import math
import os
import time
from collections.abc import Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from prometheus_client import (
    REGISTRY,
    CollectorRegistry,
    Counter,
    Gauge,
    start_http_server,
)

from src.monitoring import checks, drift, logs, windows

logger = logging.getLogger(__name__)

DEFAULT_LOG_DIR = "logs"
DEFAULT_FILES_DIR = "data/monitoring/champion"
DEFAULT_PORT = 9105
DEFAULT_INTERVAL = 900          # seconds: the leaderboard sends a request every 30 minutes
DEFAULT_LOG_DAYS = 14           # ~35 flight dates for the daily trend; the 7-date windows need ~4 days

# The file names of tracking.TEST_REPORT and tracking.DRIFT_REFERENCE, repeated here so the job does
# not import tracking.py, which needs mlflow (tests/test_monitoring_job.py checks they match)
TEST_REPORT = "test_evaluation.json"
DRIFT_REFERENCE = "drift_reference.json"

# Metrics compared with the test baseline (D-014): all of evaluate.classification_metrics
PERFORMANCE_METRICS = ["macro_f1", "accuracy",
                       "f1_on_time", "f1_moderate_delay", "f1_severe_delay",
                       "recall_on_time", "recall_moderate_delay", "recall_severe_delay",
                       "precision_on_time", "precision_moderate_delay", "precision_severe_delay"]
DAILY_METRICS = ["macro_f1", "accuracy", "recall_on_time", "recall_moderate_delay", "recall_severe_delay",
                 "on_time_share", "labelled_share"]


def load_files(folder: str | Path) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """The model version and the two monitoring files (test evaluation, drift reference) of the folder."""
    folder = Path(folder)
    version = (folder / "model_version").read_text().strip()
    evaluation, reference = (json.loads((folder / name).read_text()) for name in (TEST_REPORT, DRIFT_REFERENCE))
    return version, evaluation, reference


def check_round(flights: pd.DataFrame, version: str, evaluation: Mapping[str, Any],
                reference: Mapping[str, Any]) -> dict[str, Any]:
    """Every number of one round, as plain values (no Prometheus here, so it can be tested alone).

    `flights` are the joined live logs, in the order they were served. If the last flight served comes
    from a version other than `version` (a new champion, or no model at all), the files are out of
    date and only the scores per flight date are computed.
    """
    result: dict[str, Any] = {"model_version": version, "flights_read": len(flights),
                              "flights_labelled": int(flights["label"].notna().sum()),
                              "daily": checks.daily_performance(flights)}
    result["version_mismatch"] = bool(len(flights)) and str(flights["model_version"].iloc[-1]) != version
    if result["version_mismatch"]:
        return result

    served = flights[flights["model_version"].astype(str) == version]
    drift_flights = windows.drift_window(flights)               # inputs: the same whichever model answers
    answers = windows.drift_window(served)
    perf_flights = checks.scored(windows.performance_window(served))
    result["windows"] = {name: {"flights": len(window), "dates": window["FL_DATE"].nunique(),
                                "last_date": _last_date(window)}
                         for name, window in (("drift", drift_flights), ("performance", perf_flights))}
    if len(drift_flights):
        result["feature_psi"] = checks.feature_psi(drift_flights, reference)
        result["unseen_share"] = checks.unseen_share(drift_flights, reference)
        result["null_share"] = checks.null_share(drift_flights, list(drift.BINNING))
        result["fallback_share"] = checks.fallback_share(drift_flights)
    if len(answers):
        result["prediction_psi"] = checks.prediction_psi(answers, evaluation)
    if len(perf_flights):
        result["performance"] = checks.performance(perf_flights)
        result["groups"] = checks.group_performance(perf_flights, evaluation)
    return result


def _last_date(window: pd.DataFrame) -> date | None:
    return max(window["FL_DATE"]) if len(window) else None


class Metrics:
    """The job's Prometheus gauges, all named flight_monitor_*.

    Labelled gauges are cleared every round, so a feature, carrier or airport that left the window
    (e.g. an airport now below 200 flights) disappears instead of keeping an old value.
    """

    def __init__(self, registry: CollectorRegistry = REGISTRY):
        def gauge(name: str, doc: str, labels: tuple[str, ...] = ()) -> Gauge:
            return Gauge(f"flight_monitor_{name}", doc, labels, registry=registry)

        self.last_run = gauge("last_run_timestamp_seconds", "When the last round finished (Unix time)")
        self.duration = gauge("last_run_duration_seconds", "How long the last round took")
        self.failures = Counter("flight_monitor_run_failures", "Rounds that failed with an error", registry=registry)
        self.version_mismatch = gauge("version_mismatch", "1 if the logs come from another model version than the files")
        self.files_version = gauge("files_model_version", "Model version of the monitoring files")
        self.flights_read = gauge("flights_read", "Live flights read from the logs this round")
        self.flights_labelled = gauge("flights_labelled", "Of the flights read, those whose label has arrived")
        self.window_flights = gauge("window_flights", "Flights in a window (performance: scored flights)", ("window",))
        self.window_dates = gauge("window_dates", "Flight dates in a window (full: 7)", ("window",))
        self.window_last_date = gauge("window_last_date_timestamp_seconds", "Last flight date of a window", ("window",))
        self.feature_psi = gauge("feature_psi", "PSI of a drift feature, drift window vs training (D-015)", ("feature",))
        self.prediction_psi = gauge("prediction_psi", "PSI of the predicted classes vs the test period (D-015)")
        self.unseen_share = gauge("unseen_share", "Share of flights with a value never seen in training", ("feature",))
        self.null_share = gauge("null_share", "Share of flights with no value for a feature", ("feature",))
        self.fallback_share = gauge("fallback_share", "Share of flights answered by the fallback heuristic")
        self.performance = gauge("performance", "Model metric on the performance window (D-014)", ("metric",))
        self.baseline = gauge("baseline", "The same metric on the test period", ("metric",))
        self.daily = gauge("daily_performance", "Model metric on one labeled flight date",
                           ("flight_date", "model_version", "metric"))
        self.daily_flights = gauge("daily_flights", "Scored flights of that flight date", ("flight_date", "model_version"))
        self.group_macro_f1 = gauge("group_macro_f1", "macro_f1 of a subgroup with N >= 200 (D-016)", ("group", "value"))
        self.group_baseline = gauge("group_baseline_macro_f1", "That subgroup's macro_f1 on the test period", ("group", "value"))
        self.group_flights = gauge("group_flights", "Scored flights of that subgroup in the window", ("group", "value"))
        self._labelled = [self.window_flights, self.window_dates, self.window_last_date, self.feature_psi,
                          self.unseen_share, self.null_share, self.performance, self.baseline, self.daily,
                          self.daily_flights, self.group_macro_f1, self.group_baseline, self.group_flights]

    def publish(self, result: Mapping[str, Any], evaluation: Mapping[str, Any]) -> None:
        """Set every gauge from one round's result; whatever the round could not compute is empty."""
        for metric in self._labelled:
            metric.clear()
        self.version_mismatch.set(int(result["version_mismatch"]))
        self.files_version.set(_number(result["model_version"]))
        self.flights_read.set(result["flights_read"])
        self.flights_labelled.set(result["flights_labelled"])
        for metric in PERFORMANCE_METRICS:                      # known from the files: shown from the first round
            self.baseline.labels(metric).set(evaluation["metrics"][metric])
        for day in result["daily"]:
            self.daily_flights.labels(day["date"], day["model_version"]).set(day["flights"])
            for metric in DAILY_METRICS:
                self.daily.labels(day["date"], day["model_version"], metric).set(day[metric])

        for name, window in result.get("windows", {}).items():
            self.window_flights.labels(name).set(window["flights"])
            self.window_dates.labels(name).set(window["dates"])
            if window["last_date"] is not None:
                self.window_last_date.labels(name).set(_timestamp(window["last_date"]))
        for metric, values in (("feature_psi", self.feature_psi), ("unseen_share", self.unseen_share),
                               ("null_share", self.null_share)):
            for feature, value in result.get(metric, {}).items():
                values.labels(feature).set(value)
        self.prediction_psi.set(result.get("prediction_psi", math.nan))
        self.fallback_share.set(result.get("fallback_share", math.nan))

        if "performance" in result:
            for metric in [*PERFORMANCE_METRICS, "on_time_share"]:     # on_time_share has no test baseline
                if metric in result["performance"]:
                    self.performance.labels(metric).set(result["performance"][metric])
        for group, values in result.get("groups", {}).items():
            for value, scores in values.items():
                self.group_macro_f1.labels(group, value).set(scores["macro_f1"])
                self.group_baseline.labels(group, value).set(scores["baseline_macro_f1"])
                self.group_flights.labels(group, value).set(scores["flights"])


def _number(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return math.nan


def _timestamp(day: date) -> float:
    return datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp()


def run_round(metrics: Metrics, log_dir: str | Path, files_dir: str | Path, today: date, days: int) -> dict[str, Any]:
    """Read the files and the logs, check, publish. Returns the round's result."""
    start = time.perf_counter()
    version, evaluation, reference = load_files(files_dir)
    features = list(dict.fromkeys([*drift.BINNING, *evaluation["subgroups"]]))
    predictions = logs.read_predictions(logs.recent_files(log_dir, "predictions", today, days), features)
    labels = logs.read_labels(logs.recent_files(log_dir, "labels", today, days))
    result = check_round(logs.join(predictions, labels), version, evaluation, reference)
    metrics.publish(result, evaluation)
    metrics.duration.set(time.perf_counter() - start)
    metrics.last_run.set(time.time())
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log_dir = os.getenv("PREDICTION_LOG_DIR", DEFAULT_LOG_DIR)
    files_dir = os.getenv("MONITORING_DIR", DEFAULT_FILES_DIR)
    port = int(os.getenv("MONITOR_PORT", DEFAULT_PORT))
    interval = int(os.getenv("MONITOR_INTERVAL_SECONDS", DEFAULT_INTERVAL))
    days = int(os.getenv("MONITOR_LOG_DAYS", DEFAULT_LOG_DAYS))

    metrics = Metrics()
    start_http_server(port)
    logger.info(f"Serving /metrics on port {port}; logs {log_dir}, files {files_dir}, every {interval} s")
    while True:
        try:
            result = run_round(metrics, log_dir, files_dir, datetime.now(UTC).date(), days)
            windows_info = {name: w["flights"] for name, w in result.get("windows", {}).items()}
            logger.info(f"Round done: {result['flights_read']:,} flights read, windows {windows_info}, "
                        f"version mismatch {result['version_mismatch']}")
        except Exception:  # a bad round must not stop the job; it is counted instead
            metrics.failures.inc()
            logger.exception("Monitoring round failed")
        time.sleep(interval)


if __name__ == "__main__":
    main()
