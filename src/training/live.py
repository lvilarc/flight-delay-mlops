"""The live flights as training data: the leaderboard's flights whose outcome we already know (D-024).

The API on VM3 logs every live flight (predictions) and its outcome, hours later (labels). This
module joins the two, checks them and writes one CSV, data/live/flights.csv, which the Retrain
workflow versions with DVC. data/raw stays as it is: 2022-2023, downloaded from BTS.

Every flight received is kept, with an empty label while its outcome has not come, so the file
itself says how complete each flight date is:

- the test is the newest dates with at least 95% of their labels, the limit the monitoring uses
  (windows.py): flights arrive in order of departure, so half a date is mostly morning flights;
- training uses every labelled flight of the dates before the test, complete or not.

Who answered a flight (which model, or the fallback) does not matter here: the label is what
really happened.

Usage, on a copy of VM3's logs:

    python -m src.training.live --logs vm3-logs --out data/live/flights.csv
"""

import argparse
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

from src.monitoring import logs, windows
from src.training import dataset
from src.training.labels import CLASSES
from src.training.paths import PROJECT_ROOT
from src.training.splits import Period

LIVE_FILE = PROJECT_ROOT / "data" / "live" / "flights.csv"
MAX_BAD_SHARE = 0.01        # more broken rows than this means the logs are wrong, not a few flights
ALL_DAYS = 3650             # read every log file, not only the recent ones as the monitoring does


def logged_features() -> dict[str, list[str]]:
    """The allowed features taken from the logs, by group. Calendar ones are derived from FL_DATE, as in the API."""
    allowed = yaml.safe_load(dataset.COLUMNS_FILE.read_text())["allowed_features"]
    return {group: columns for group, columns in allowed.items() if group != "calendar"}


def collect(log_dir: str | Path) -> pd.DataFrame:
    """Every live flight in the logs with its label (empty if it has not come), in a fixed order.

    The order makes the same logs give the same file, so DVC gives them the same version.
    """
    today = date.today()
    features = [column for columns in logged_features().values() for column in columns]
    predictions = logs.read_predictions(logs.recent_files(log_dir, "predictions", today, ALL_DAYS), features)
    labels = logs.read_labels(logs.recent_files(log_dir, "labels", today, ALL_DAYS))
    flights = logs.join(predictions, labels)
    return flights[[*logs.KEY, "FL_DATE", *features, "label"]].sort_values(["FL_DATE", *logs.KEY], ignore_index=True)


def broken_rows(flights: pd.DataFrame, after: date) -> dict[str, pd.Series]:
    """For each check, which rows fail it. `after` is the last day of data/raw: a live flight is always newer."""
    features = logged_features()
    broken = {
        "missing value": flights[["FL_DATE", *features["numeric"], *features["categorical"]]].isna().any(axis=1),
        "date already in data/raw": flights["FL_DATE"].map(lambda day: pd.notna(day) and day <= after).astype(bool),
        "distance not positive": flights["DISTANCE"] <= 0,
        "unknown label": flights["label"].notna() & ~flights["label"].isin(CLASSES),
    }
    for column in ("CRS_DEP_TIME", "CRS_ARR_TIME"):     # hhmm, midnight is 0 or 2400
        broken[f"{column} is not a time"] = ~flights[column].between(0, 2400) | (flights[column] % 100 > 59)
    return broken


def validate(flights: pd.DataFrame, after: date) -> pd.DataFrame:
    """The flights without the broken rows. Fails if there is nothing to train on or too many are broken."""
    if flights.empty:
        raise ValueError("No live flight in the logs")
    broken = broken_rows(flights, after)
    bad = pd.concat(broken.values(), axis=1).any(axis=1)
    counts = {name: int(rows.sum()) for name, rows in broken.items() if rows.any()}
    if bad.mean() > MAX_BAD_SHARE:
        raise ValueError(f"{bad.mean():.1%} of the live flights are broken (limit {MAX_BAD_SHARE:.0%}): {counts}")
    if counts:
        print(f"Dropped {int(bad.sum()):,} broken flights: {counts}")
    valid = flights[~bad].reset_index(drop=True)
    if valid["label"].isna().all():
        raise ValueError("No live flight has its label yet")
    return valid


def read(path: str | Path | None = None) -> pd.DataFrame:
    """The live flights as `collect` wrote them, with FL_DATE as dates. Reads LIVE_FILE by default."""
    path = Path(path or LIVE_FILE)
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist: the Retrain workflow collects the live flights")
    # An empty cell is a gap; "NA" would be a code
    flights = pd.read_csv(path, keep_default_na=False, na_values=[""], low_memory=False)
    flights["FL_DATE"] = pd.to_datetime(flights["FL_DATE"]).dt.date
    return flights


def split_dates(flights: pd.DataFrame, n_test: int) -> tuple[date, Period]:
    """The last day to train on and the first and last day of the test, its `n_test` newest labelled dates."""
    dates = windows.labeled_dates(flights)
    if len(dates) < n_test:
        raise ValueError(f"The test needs {n_test} labelled flight dates, the logs have {len(dates)}")
    test = dates[-n_test:]
    before = flights[flights["label"].notna() & (flights["FL_DATE"] < test[0])]
    if before.empty:
        raise ValueError(f"No labelled live flight before the test ({test[0]}..{test[-1]}): nothing new to train on")
    return before["FL_DATE"].max(), (test[0], test[-1])


def _model_rows(flights: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Labelled live flights as dataset.load_period returns the raw ones: typed features, FL_DATE and target."""
    rows = flights[flights["label"].notna()].copy()
    day = pd.to_datetime(rows["FL_DATE"])
    rows["FL_DATE"] = day
    rows["MONTH"], rows["DAY_OF_MONTH"], rows["DAY_OF_WEEK"] = day.dt.month, day.dt.day, day.dt.dayofweek + 1
    categorical = dataset.feature_groups(features)["categorical"]
    for column in features:
        if column in categorical:
            rows[column] = rows[column].astype("category")
        else:
            rows[column] = rows[column].astype(
                "int16" if pd.api.types.is_integer_dtype(rows[column]) else "float32")
    rows["target"] = pd.Categorical(rows["label"], categories=CLASSES, ordered=True)
    return rows[[*features, "FL_DATE", "target"]].sort_values("FL_DATE", kind="stable", ignore_index=True)


def load_days(period: Period, features: list[str], whole_dates: bool = False,
              raw_dir: Path | None = None, live_file: str | Path | None = None) -> pd.DataFrame:
    """The flights of any period, from data/raw up to its last day and from the live flights after it.

    Same columns and order as dataset.load_period. `whole_dates` keeps only the live dates with
    (almost) all their labels: what a test needs.
    """
    raw_dir = raw_dir or dataset.RAW_DIR
    last_raw = dataset.available_days(raw_dir)[1]
    if period[1] <= last_raw:
        return dataset.load_period(period, features, raw_dir)

    flights = read(live_file)
    days = set(windows.labeled_dates(flights)) if whole_dates else set(flights["FL_DATE"])
    flights = flights[flights["FL_DATE"].isin(days) & flights["FL_DATE"].between(period[0], period[1])]
    live = _model_rows(flights, features)
    if period[0] > last_raw:
        return live

    raw = dataset.load_period((period[0], last_raw), features, raw_dir)
    for column in features:                     # the raw types win: the model's input schema comes from them
        if isinstance(raw[column].dtype, pd.CategoricalDtype):
            categories = pd.api.types.union_categoricals([raw[column], live[column]]).categories
            raw[column] = raw[column].cat.set_categories(categories)
            live[column] = live[column].cat.set_categories(categories)
        else:
            live[column] = live[column].astype(raw[column].dtype)
    return pd.concat([raw, live], ignore_index=True)


def main(argv: list[str] | None = None) -> Path:
    """Collect the live flights from the logs, check them and write the CSV. Returns its path."""
    parser = argparse.ArgumentParser(description="Turn VM3's live logs into training data.")
    parser.add_argument("--logs", required=True, help="folder with the predictions-live and labels-live files")
    parser.add_argument("--out", default=str(LIVE_FILE), help="CSV to write")
    parser.add_argument("--after", type=date.fromisoformat,
                        help="last day of data/raw (default: read from its file names)")
    args = parser.parse_args(argv)

    after = args.after or dataset.available_days(dataset.RAW_DIR)[1]
    flights = validate(collect(args.logs), after)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    flights.to_csv(out, index=False)

    labelled = flights["label"].notna()
    ready = windows.labeled_dates(flights)
    print(f"{len(flights):,} live flights, {int(labelled.sum()):,} with a label, "
          f"{flights['FL_DATE'].min()}..{flights['FL_DATE'].max()}; {len(ready)} dates ready for a test. "
          f"Written to {out}")
    return out


if __name__ == "__main__":
    main()
