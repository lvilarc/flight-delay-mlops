"""Decide from the monitoring metrics if the model in production got worse, so it must be retrained (D-024).

Reads what the monitoring job on VM3 already publishes (src/monitoring/job.py): the macro-F1 of the
last 7 labelled flight dates and the champion's macro-F1 on its test. It computes nothing new, so
the trigger, the alerts and the dashboard always agree.

Only performance confirmed by the labels counts. Drift alone never starts a retraining (D-017), and
neither does accuracy: it mostly follows how many flights were on time that week.

Usage:

    curl -fsS localhost:9105/metrics | python -m src.training.trigger
"""

import argparse
import re
import sys

from src.monitoring.windows import WINDOW_DATES
from src.training import train

SAMPLE = re.compile(r'^(?P<name>\w+)(?:\{(?P<labels>[^}]*)\})?\s+(?P<value>\S+)$')


def read_metric(text: str, name: str, **labels: str) -> float | None:
    """The value of one metric in Prometheus' text format, or None if it is not published."""
    for line in text.splitlines():
        match = SAMPLE.match(line)
        if match and match["name"] == name and dict(re.findall(r'(\w+)="([^"]*)"', match["labels"] or "")) == labels:
            return float(match["value"])
    return None


def decide(text: str, margin: float) -> tuple[bool, str]:
    """Whether to retrain, and the reason in one sentence. Unsure (no score, few dates) means no."""
    if read_metric(text, "flight_monitor_version_mismatch") != 0:
        return False, "no score: the monitoring has no finished round, or its files are for another model version"
    score = read_metric(text, "flight_monitor_performance", metric="macro_f1")
    test = read_metric(text, "flight_monitor_baseline", metric="macro_f1")
    dates = read_metric(text, "flight_monitor_window_dates", window="performance") or 0
    if score is None or test is None:
        return False, "no score: no labelled flight date of the model in production yet"
    numbers = f"macro-F1 {score:.3f} on the last {dates:.0f} labelled dates, {test:.3f} on its test (margin {margin})"
    if dates < WINDOW_DATES:
        return False, f"too early, {WINDOW_DATES} labelled dates are needed: {numbers}"
    if score < test - margin:
        return True, f"performance dropped: {numbers}"
    return False, f"no degradation: {numbers}"


def main(argv: list[str] | None = None) -> bool:
    """Read the metrics from stdin and print the reason, then retrain=true or retrain=false as the last line."""
    parser = argparse.ArgumentParser(description="Decide if the model in production must be retrained.")
    parser.add_argument("--margin", type=float, help="allowed drop of macro-F1 (default: configs/train.yaml)")
    args = parser.parse_args(argv)
    margin = train.load_config(train.DEFAULT_CONFIG, [])["retrain"]["margin"] if args.margin is None else args.margin
    retrain, reason = decide(sys.stdin.read(), margin)
    print(reason)
    print(f"retrain={str(retrain).lower()}")
    return retrain


if __name__ == "__main__":
    main()
