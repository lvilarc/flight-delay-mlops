"""Load the flight data for training, already split into train / validation / test.

First version of the data loading, only for the first training tests. The split is a simple
calendar split (train = 2022, validation = 2023 Jan-Jun, test = 2023 Jul-Dec) and is not final:
it will be replaced once the data pipeline and the split decision (D-008) are settled.

Rows and target follow configs/allowed_columns.yaml: cancelled, diverted and rows without
ARR_DELAY are dropped, and ARR_DELAY becomes the 3-class target.
"""

from collections.abc import Hashable
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
COLUMNS_FILE = PROJECT_ROOT / "configs" / "allowed_columns.yaml"

SPLIT_STRATEGY = "calendar"
SPLITS = {                                  # inclusive months, one CSV per month
    "train": ("2022-01", "2022-12"),
    "validation": ("2023-01", "2023-06"),
    "test": ("2023-07", "2023-12"),
}

CLASSES = ["on_time", "moderate_delay", "severe_delay"]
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


def split_files(split: str, raw_dir: Path = RAW_DIR) -> list[Path]:
    """The monthly CSVs (ontime_YYYY_MM.csv) that make up one split. Fails if a month is missing."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}, expected one of {list(SPLITS)}")
    start, end = SPLITS[split]
    months = pd.period_range(start, end, freq="M")
    files = [raw_dir / f"ontime_{m.year}_{m.month:02d}.csv" for m in months]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"Missing raw files for the {split} split in {raw_dir}: {missing}")
    return files


def _load_month(path: Path, features: list[str], categorical: list[str]) -> pd.DataFrame:
    """Read one month with compact types, keep eligible flights and add the target.

    Numbers keep their kind from the CSV (whole numbers like CRS_DEP_TIME or MONTH stay integers),
    since the model's input schema is derived from these types and the API sends them the same way.
    """
    dtypes: dict[Hashable, Any] = {col: "category" for col in categorical}
    usecols = list(dict.fromkeys([*features, "FL_DATE", "ARR_DELAY", "CANCELLED", "DIVERTED"]))
    month = pd.read_csv(path, usecols=usecols, dtype=dtypes)
    for col in features:
        if col not in categorical:
            month[col] = month[col].astype("int16" if pd.api.types.is_integer_dtype(month[col]) else "float32")
    month = month.loc[(month.CANCELLED == 0) & (month.DIVERTED == 0) & month.ARR_DELAY.notna()]
    month["FL_DATE"] = pd.to_datetime(month.FL_DATE, format=DATE_FORMAT)
    month["target"] = pd.cut(
        month.ARR_DELAY, [-float("inf"), 15, 60, float("inf")], right=False, labels=CLASSES
    )
    return month.filter(items=[*features, "FL_DATE", "target"])


def load_split(split: str, features: list[str], raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load one split with the given features, plus FL_DATE (for the split's dates) and target."""
    categorical = feature_groups(features)["categorical"]
    parts = [_load_month(path, features, categorical) for path in split_files(split, raw_dir)]

    # Each month has its own category list; align them so concat keeps the compact category type
    for col in categorical:
        categories = pd.api.types.union_categoricals([part[col] for part in parts]).categories
        for part in parts:
            part[col] = part[col].cat.set_categories(categories)

    return pd.concat(parts, ignore_index=True)
