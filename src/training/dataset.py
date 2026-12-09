"""Load the flight data for training: the days of a period, from the monthly CSVs.

Which days are train, validation and test comes from src/training/splits.py. train.py loads the
plan's development period once and cuts each fold out of it with rows_in.

Rows follow configs/allowed_columns.yaml: cancelled, diverted and rows without ARR_DELAY are
dropped. The target comes from src/training/labels.py.
"""

from collections.abc import Hashable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.training.labels import delay_class
from src.training.paths import PROJECT_ROOT
from src.training.splits import Period

RAW_DIR = PROJECT_ROOT / "data" / "raw"
COLUMNS_FILE = PROJECT_ROOT / "configs" / "allowed_columns.yaml"

DATE_FORMAT = "%m/%d/%Y %I:%M:%S %p"        # FL_DATE in the CSVs: "1/1/2022 12:00:00 AM"


def feature_groups(features: list[str]) -> dict[str, list[str]]:
    """Group the chosen features as in allowed_features (numeric, categorical, calendar).

    Fails if a feature is not in allowed_features, so features changed by a run-time override
    get the same check as the ones in configs/train.yaml.
    """
    allowed = yaml.safe_load(COLUMNS_FILE.read_text())["allowed_features"]
    not_allowed = sorted(set(features) - {col for group in allowed.values() for col in group})
    if not_allowed:
        raise ValueError(f"Features not in allowed_features (configs/allowed_columns.yaml): {not_allowed}")
    return {group: [col for col in features if col in cols] for group, cols in allowed.items()}


def available_days(raw_dir: Path = RAW_DIR) -> Period:
    """First day of the first monthly CSV and last day of the last one: the days the plan can use."""
    months = sorted(pd.Period(f.stem.removeprefix("ontime_").replace("_", "-"), freq="M")
                    for f in raw_dir.glob("ontime_*.csv"))
    if not months:
        raise FileNotFoundError(f"No raw files (ontime_YYYY_MM.csv) in {raw_dir}")
    return months[0].start_time.date(), months[-1].end_time.date()


def month_files(period: Period, raw_dir: Path = RAW_DIR) -> list[Path]:
    """The monthly CSVs (ontime_YYYY_MM.csv) that cover a period. Fails if a month is missing."""
    months = pd.period_range(period[0], period[1], freq="M")
    files = [raw_dir / f"ontime_{m.year}_{m.month:02d}.csv" for m in months]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"Missing raw files for {period[0]}..{period[1]} in {raw_dir}: {missing}")
    return files


def history_only_columns() -> list[str]:
    """Columns allowed only as historical outcomes, never as model inputs."""
    return list(yaml.safe_load(COLUMNS_FILE.read_text())["roles"]["history_only"])


def _load_month(
    path: Path,
    features: list[str],
    categorical: list[str],
    history_only: Sequence[str] = (),
) -> pd.DataFrame:
    """Read one month with compact types, keep eligible flights and add the target.

    Numbers keep their kind from the CSV (whole numbers like CRS_DEP_TIME or MONTH stay integers),
    since the model's input schema is derived from these types and the API sends them the same way.
    `history_only` columns are returned for offline historical aggregation, never as model inputs.
    """
    dtypes: dict[Hashable, Any] = {col: "category" for col in categorical}
    dtypes.update({col: "float32" for col in history_only})
    usecols = list(dict.fromkeys([*features, *history_only, "FL_DATE", "ARR_DELAY", "CANCELLED", "DIVERTED"]))
    month = pd.read_csv(path, usecols=usecols, dtype=dtypes)
    for col in features:
        if col not in categorical:
            month[col] = month[col].astype("int16" if pd.api.types.is_integer_dtype(month[col]) else "float32")
    month = month.loc[(month.CANCELLED == 0) & (month.DIVERTED == 0) & month.ARR_DELAY.notna()]
    month["FL_DATE"] = pd.to_datetime(month.FL_DATE, format=DATE_FORMAT)
    month["target"] = delay_class(month.ARR_DELAY)
    return month.filter(items=[*features, *history_only, "FL_DATE", "target"])


def load_period(
    period: Period,
    features: list[str],
    raw_dir: Path = RAW_DIR,
    history_only: Sequence[str] = (),
) -> pd.DataFrame:
    """Load the flights of a period with the given features, plus FL_DATE and target.

    Rows are sorted by FL_DATE, so rows_in can cut a fold out of the result by position.
    `history_only` columns may be used for offline aggregate features but not passed to a model.
    """
    invalid_history = sorted(set(history_only) - set(history_only_columns()))
    if invalid_history:
        raise ValueError(f"Not in roles.history_only (configs/allowed_columns.yaml): {invalid_history}")
    overlap = sorted(set(history_only) & set(features))
    if overlap:
        raise ValueError(f"Columns cannot be both model features and history_only: {overlap}")

    categorical = feature_groups(features)["categorical"]
    start, end = pd.Timestamp(period[0]), pd.Timestamp(period[1])
    parts = []
    for path in month_files(period, raw_dir):
        month = _load_month(path, features, categorical, history_only)
        parts.append(month.loc[month.FL_DATE.between(start, end)].sort_values("FL_DATE", kind="stable"))

    # Each month has its own category list; align them so concat keeps the compact category type
    for col in categorical:
        categories = pd.api.types.union_categoricals([part[col] for part in parts]).categories
        for part in parts:
            part[col] = part[col].cat.set_categories(categories)

    return pd.concat(parts, ignore_index=True)


def rows_in(df: pd.DataFrame, period: Period) -> pd.DataFrame:
    """The rows of `df` (sorted by FL_DATE, as load_period returns it) whose day is in the period.

    A positional slice instead of a boolean mask: the slice shares memory with `df` instead of
    copying it, which matters with the whole development period loaded and overlapping folds.
    """
    first = df.FL_DATE.searchsorted(pd.Timestamp(period[0]))
    stop = df.FL_DATE.searchsorted(pd.Timestamp(period[1]) + pd.Timedelta(days=1))
    return df.iloc[first:stop]
