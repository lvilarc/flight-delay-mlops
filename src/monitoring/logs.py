"""Read the leaderboard's production logs (D-013) and line up each prediction with its label.

The API writes one JSON line per flight served (predictions-<mode>-YYYY-MM-DD-<pid>.jsonl) and one
per outcome delivered later (labels-<mode>-...). Only `live` traffic is read: sandbox requests are
tests and would mix into the production numbers.

The day in a file name is when the API answered, not the flight date. The 7-date drift window
covers about 3 days of production (one flight date every ~9.5 hours, notebooks/03_live_logs.ipynb)
and labels come up to 10 hours later, so the job only reads the files of the last few days instead
of every file since the start.
"""

import json
import re
from collections.abc import Iterable, Sequence
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

KEY = ["request_id", "index"]       # one flight: the request it came in and its position in it
FILE_NAME = re.compile(r"^(?P<kind>predictions|labels)-live-(?P<day>\d{4}-\d{2}-\d{2})-\d+\.jsonl$")


def recent_files(directory: str | Path, kind: str, today: date, days: int) -> list[Path]:
    """The live files of `kind` written on the last `days` days up to `today`, oldest first."""
    first = today - timedelta(days=days - 1)
    found = []
    for path in Path(directory).glob(f"{kind}-live-*.jsonl"):
        match = FILE_NAME.match(path.name)
        if match and first <= date.fromisoformat(match["day"]) <= today:
            found.append(path)
    return sorted(found)


def _lines(files: Iterable[Path]) -> Iterable[dict]:
    """Every JSON line of the files. A line cut short (the API was writing it) is skipped."""
    for path in files:
        with path.open(encoding="utf-8") as file:
            for line in file:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def read_predictions(files: Iterable[Path], features: Sequence[str]) -> pd.DataFrame:
    """One row per flight served: key, model version, source, prediction, FL_DATE and `features`.

    A flight logged twice (the same request_id and index, e.g. a retried request) keeps its first
    line, so it is never counted twice.
    """
    columns = [*KEY, "model_version", "source", "prediction", "FL_DATE", *features]
    rows = []
    for line in _lines(files):
        record = line.get("record") or {}
        rows.append([line.get("request_id"), line.get("index"), line.get("model_version"),
                     line.get("source"), line.get("prediction"), record.get("FL_DATE"),
                     *(record.get(feature) for feature in features)])
    flights = pd.DataFrame(rows, columns=columns).drop_duplicates(KEY, keep="first")
    flights["FL_DATE"] = pd.to_datetime(flights["FL_DATE"]).dt.date
    return flights.reset_index(drop=True)


def read_labels(files: Iterable[Path]) -> pd.DataFrame:
    """One row per delivered outcome: key and label (the true delay class). Duplicates keep the first."""
    rows = [[line.get("request_id"), line.get("index"), line.get("label")] for line in _lines(files)]
    return pd.DataFrame(rows, columns=[*KEY, "label"]).drop_duplicates(KEY, keep="first").reset_index(drop=True)


def join(predictions: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """The predictions with a `label` column, empty (NaN) for flights whose outcome has not come yet."""
    return predictions.merge(labels, on=KEY, how="left", validate="one_to_one")
