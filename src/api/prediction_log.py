"""Prediction log (D-013): one JSON line per flight served, and one per rejected request.

Building the lines and writing them are kept apart. The build_* functions only shape data and
touch no file; PredictionLog only appends text to files. The monitoring job reads these files
with pandas, joins them with the labels when they arrive, and computes drift on the records.
"""

import json
import logging
import os
import threading
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

DEFAULT_LOG_DIR = "logs"

LogKind = Literal["predictions", "rejected", "labels"]


def build_prediction_lines(
    records: list[dict[str, Any]],
    classes: list[str],
    *,
    sources: list[str],
    request_id: str,
    served_at: datetime,
    model_version: str | None,
    run_id: str | None,
    mode: str = "live",
) -> list[dict[str, Any]]:
    """One line per flight: the record as received, next to what was predicted for it.

    records[i], classes[i] and sources[i] are the same flight: the API answers in the order it
    received. The source is per flight, since a flight with a missing feature is answered by the
    fallback while the rest of its batch goes to the model.
    The record is the raw one, before validation, so it keeps the columns the schema drops
    (e.g. OP_CARRIER_FL_NUM).
    """
    if not len(records) == len(classes) == len(sources):
        raise ValueError(f"{len(records)} records, {len(classes)} predictions, {len(sources)} sources")
    served = served_at.isoformat()
    return [
        {
            "request_id": request_id,
            "mode": mode,
            "index": index,
            "served_at": served,
            "model_version": model_version,
            "run_id": run_id,
            "source": source,
            "prediction": predicted,
            "probabilities": None,          # the served model does not expose them yet (D-013)
            "record": record,
        }
        for index, (record, predicted, source) in enumerate(zip(records, classes, sources))
    ]


def build_rejected_line(
    body: bytes,
    errors: list[dict[str, Any]],
    *,
    request_id: str,
    received_at: datetime,
    mode: str | None = None,
) -> dict[str, Any]:
    """One line per rejected request (HTTP 422): what was received and why it failed.

    The body is kept as text, not parsed: a rejected request may not even be valid JSON.
    """
    return {
        "request_id": request_id,
        "mode": mode,
        "received_at": received_at.isoformat(),
        "errors": errors,
        "body": body.decode("utf-8", errors="replace"),
    }


def build_label_lines(
    labels: list[str],
    outcomes: list[dict[str, Any]],
    *,
    request_id: str,
    mode: str,
    received_at: datetime,
) -> list[dict[str, Any]]:
    """One line per delivered outcome, keyed to its prediction by request ID and index."""
    if len(labels) != len(outcomes):
        raise ValueError(f"{len(labels)} labels but {len(outcomes)} outcomes")
    received = received_at.isoformat()
    return [
        {
            "request_id": request_id,
            "mode": mode,
            "index": index,
            "received_at": received,
            "label": label,
            "outcome": outcome,
        }
        for index, (label, outcome) in enumerate(zip(labels, outcomes))
    ]


class PredictionLog:
    """Appends log lines to one file per day and per process.

    Files are <kind>[-<mode>]-YYYY-MM-DD-<pid>.jsonl in `directory` (default:
    $PREDICTION_LOG_DIR, else logs/). The day is when the API answered and only splits the files;
    analyses use each flight's FL_DATE. One file per process, so several Uvicorn workers never
    share a file; the lock keeps two requests of the same process from mixing their lines.

    A failed write never reaches the caller, since the prediction was already answered: it is
    logged and counted in `failures` (exported to Prometheus with D-014).
    """

    def __init__(self, directory: str | Path | None = None):
        self.directory = Path(directory or os.getenv("PREDICTION_LOG_DIR", DEFAULT_LOG_DIR))
        self.failures = 0
        self._lock = threading.Lock()

    def path(self, kind: LogKind, day: date, mode: str | None = None) -> Path:
        """Return the daily file for this kind and, when provided, leaderboard mode."""
        if mode not in (None, "live", "sandbox"):
            raise ValueError(f"Unsupported leaderboard mode: {mode!r}")
        mode_part = f"-{mode}" if mode is not None else ""
        return self.directory / f"{kind}{mode_part}-{day.isoformat()}-{os.getpid()}.jsonl"

    def append(
        self,
        kind: LogKind,
        lines: list[dict[str, Any]],
        when: datetime,
        *,
        mode: str | None = None,
    ) -> bool:
        """Append the lines in one write. Returns False (and counts a failure) if it fails."""
        try:
            text = "".join(json.dumps(line, default=str) + "\n" for line in lines)
            with self._lock:
                self.directory.mkdir(parents=True, exist_ok=True)
                with self.path(kind, when.date(), mode).open("a", encoding="utf-8") as file:
                    file.write(text)
            return True
        except Exception:  # noqa: BLE001 - any failure: logging must never break a prediction
            self.record_failure(f"Could not write {len(lines)} line(s) to the {kind} log in {self.directory}")
            return False

    def record_failure(self, message: str) -> None:
        """Count a lost log entry and report it with the current exception. Call it inside `except`."""
        with self._lock:
            self.failures += 1
        logger.exception(message)
