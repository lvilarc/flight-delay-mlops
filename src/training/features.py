"""Derived features from the history of the training flights (D-018).

A scikit-learn step placed before the preprocessing, so the model is saved with it and the API
sends only the raw columns: the tables below are fitted attributes, not a database.

Blocks (configs/train.yaml, `derived.blocks`):
- ROUTE, ORIGIN_HOUR, DEST_HOUR, CARRIER_ORIGIN: smoothed share of delayed (>= 15 min) and of
  severe (>= 60 min) flights for that combination, pulled toward the overall share when the
  combination has few flights: (count + smoothing * overall share) / (flights + smoothing).
- PADDING: scheduled duration minus the route's mean actual gate-to-gate time
  (ACTUAL_ELAPSED_TIME, a history-only column: never a model input).
- TRAFFIC: mean flights per day at the origin, at the destination and on the route.
- HOLIDAY: days from the flight to the nearest US federal holiday (negative = before it, 15 = far).
- TZ_SHIFT: hours between the origin and destination time zones, from the scheduled times.

Strict past only: in fit_transform each training row gets values built only from the days before
its own day, so no row ever sees its own label or its own day. The `prior` flights passed to fit
(the burn-in months) are history only, so the first training rows already have a past. fit then
freezes the totals over every flight it saw; transform (validation, test, serving) reads those
frozen tables, which come from days before any flight it is given.
"""

from typing import Any

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.base import BaseEstimator, TransformerMixin

from src.training.labels import CLASSES

TRUSTED_TYPE = "src.training.features.DerivedFeatures"   # for MLflow's skops loader
HISTORY_ONLY = "ACTUAL_ELAPSED_TIME"                      # aggregated over past days, never an input
DATE = "FL_DATE"

# Groups of flights the history is counted for: name -> the columns that identify the group
KEYS: dict[str, tuple[str, ...]] = {
    "ROUTE": ("ORIGIN", "DEST"),
    "ORIGIN_HOUR": ("ORIGIN", "DEP_HOUR"),
    "DEST_HOUR": ("DEST", "ARR_HOUR"),
    "CARRIER_ORIGIN": ("OP_UNIQUE_CARRIER", "ORIGIN"),
    "ORIGIN": ("ORIGIN",),
    "DEST": ("DEST",),
}
RATE_BLOCKS = ("ROUTE", "ORIGIN_HOUR", "DEST_HOUR", "CARRIER_ORIGIN")
BLOCKS = (*RATE_BLOCKS, "PADDING", "TRAFFIC", "HOLIDAY", "TZ_SHIFT")

# Raw columns each block reads (besides FL_DATE); DEP_HOUR and ARR_HOUR come from the hhmm times
NEEDS: dict[str, tuple[str, ...]] = {
    "ROUTE": ("ORIGIN", "DEST"),
    "ORIGIN_HOUR": ("ORIGIN", "CRS_DEP_TIME"),
    "DEST_HOUR": ("DEST", "CRS_ARR_TIME"),
    "CARRIER_ORIGIN": ("OP_UNIQUE_CARRIER", "ORIGIN"),
    "PADDING": ("ORIGIN", "DEST", "CRS_ELAPSED_TIME"),
    "TRAFFIC": ("ORIGIN", "DEST"),
    "HOLIDAY": (),
    "TZ_SHIFT": ("CRS_DEP_TIME", "CRS_ARR_TIME", "CRS_ELAPSED_TIME"),
}
HOLIDAY_CAP = 15                    # days; farther from any holiday counts as 15
STATS = ("n", "late", "severe", "actual")   # per group: flights, delayed, severe, sum of actual minutes


def output_columns(blocks: list[str]) -> list[str]:
    """The numeric columns the blocks add, in output order."""
    columns: list[str] = []
    for block in blocks:
        if block in RATE_BLOCKS:
            columns += [f"{block}_DELAY_RATE", f"{block}_SEVERE_RATE"]
        elif block == "PADDING":
            columns.append("SCHED_PADDING")
        elif block == "TRAFFIC":
            columns += ["ORIGIN_DAILY_FLIGHTS", "DEST_DAILY_FLIGHTS", "ROUTE_DAILY_FLIGHTS"]
        elif block == "HOLIDAY":
            columns.append("DAYS_TO_HOLIDAY")
        elif block == "TZ_SHIFT":
            columns.append("TZ_SHIFT")
    return columns


def check(blocks: list[str], features: list[str]) -> None:
    """Fail early on an unknown block, a repeated one, or a block whose raw columns are not features."""
    unknown = sorted(set(blocks) - set(BLOCKS))
    if unknown:
        raise ValueError(f"derived.blocks: unknown {unknown}, expected some of {list(BLOCKS)}")
    if len(set(blocks)) != len(blocks):
        raise ValueError(f"derived.blocks: a block is listed twice: {blocks}")
    missing = sorted({col for block in blocks for col in NEEDS[block]} - set(features))
    if missing:
        raise ValueError(f"derived.blocks need these columns in `features`: {missing}")


def _minutes(hhmm: pd.Series) -> np.ndarray:
    """Minutes after midnight from a local hhmm time (2400, midnight, becomes 1440)."""
    values = hhmm.to_numpy(dtype="int64")
    return (values // 100) * 60 + values % 100


def _day_numbers(dates: pd.Series) -> np.ndarray:
    """Days since 1970-01-01 for FL_DATE given as dates or ISO strings ("2025-05-15")."""
    return pd.to_datetime(dates).to_numpy().astype("datetime64[D]").astype("int64")


def _key_frame(X: pd.DataFrame, as_text: bool = False) -> pd.DataFrame:
    """The columns the groups are keyed on: the categories, plus the departure and arrival hour.

    as_text turns categories into plain text, to look them up in the frozen tables (whose keys are text).
    Training keeps the category type, which is much faster to group on millions of rows.
    """
    frame = pd.DataFrame(index=X.index)
    for col in ("ORIGIN", "DEST", "OP_UNIQUE_CARRIER"):
        if col in X:
            frame[col] = X[col].astype(str).to_numpy() if as_text else X[col].array
    if "CRS_DEP_TIME" in X:
        frame["DEP_HOUR"] = X["CRS_DEP_TIME"].to_numpy(dtype="int64") // 100 % 24
    if "CRS_ARR_TIME" in X:
        frame["ARR_HOUR"] = X["CRS_ARR_TIME"].to_numpy(dtype="int64") // 100 % 24
    return frame


def _outcomes(y: Any, actual: Any, n_rows: int) -> np.ndarray:
    """Per flight: 1, delayed (0/1), severe (0/1), actual minutes (0 when missing), in STATS order.

    CLASSES is ordered on_time, moderate_delay, severe_delay: code >= 1 is a delay of 15+ minutes.
    """
    codes = pd.Categorical(np.asarray(y), categories=CLASSES).codes
    if (codes < 0).any():
        raise ValueError(f"Labels must be one of {CLASSES}")
    minutes = np.zeros(n_rows) if actual is None else np.nan_to_num(np.asarray(actual, dtype="float64"))
    return np.column_stack([np.ones(n_rows), codes >= 1, codes == 2, minutes])


def _sums(index: np.ndarray, size: int, outcomes: np.ndarray) -> np.ndarray:
    """Totals of the outcomes per index value 0..size-1 (one row per value, STATS columns)."""
    return np.column_stack([np.bincount(index, weights=outcomes[:, i], minlength=size) for i in range(len(STATS))])


def _group_codes(keys: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, list[list[Any]]]:
    """A number per row for its group of `columns` (0..n_groups-1), and each group's values per column.

    Works on integer codes rather than on the text values, which matters with millions of rows.
    """
    combined = np.zeros(len(keys), dtype="int64")
    levels = []
    for col in columns:
        codes, uniques = pd.factorize(keys[col], sort=True)
        combined = combined * len(uniques) + codes
        levels.append(uniques)
    groups, codes = np.unique(combined, return_inverse=True)
    values = []
    for level in reversed(levels):                              # undo the mixing, last column first
        values.append(np.asarray(level)[groups % len(level)].tolist())
        groups = groups // len(level)
    return codes, values[::-1]


def _counts_before_each_day(codes: np.ndarray, day_index: np.ndarray, n_days: int,
                            outcomes: np.ndarray) -> np.ndarray:
    """For each row, the totals of its group (codes) over the days strictly before the row's day.

    Sums per (group, day) in group-then-day order; the running total within a group minus that day's
    own total is what the group had before the day.
    """
    group_day, row_cell = np.unique(codes * n_days + day_index, return_inverse=True)
    daily = _sums(row_cell, len(group_day), outcomes)
    running = np.cumsum(daily, axis=0)
    group = group_day // n_days
    first_cell = np.r_[True, group[1:] != group[:-1]]           # the group's earliest day
    group_start = (running - daily)[first_cell]                 # running total before the group begins
    before = running - daily - group_start[np.cumsum(first_cell) - 1]
    return before[row_cell]


def _holiday_distance(days: np.ndarray) -> np.ndarray:
    """Signed days to the nearest US federal holiday (negative = before it); HOLIDAY_CAP or more away is HOLIDAY_CAP."""
    unique = np.unique(days)
    first = np.datetime64(int(unique[0]) - 400, "D")
    last = np.datetime64(int(unique[-1]) + 400, "D")
    holidays = USFederalHolidayCalendar().holidays(str(first), str(last))
    marks = holidays.to_numpy().astype("datetime64[D]").astype("int64")
    if len(marks) == 0:
        return np.full(len(days), float(HOLIDAY_CAP))
    gaps = unique[:, None] - marks[None, :]                    # few hundred days x few dozen holidays
    nearest = gaps[np.arange(len(unique)), np.abs(gaps).argmin(axis=1)]
    per_day = np.where(np.abs(nearest) >= HOLIDAY_CAP, HOLIDAY_CAP, nearest).astype("float64")   # far: no sign
    return per_day[np.searchsorted(unique, days)]


def _tz_shift(X: pd.DataFrame) -> np.ndarray:
    """Whole hours between the destination and origin time zones (positive = flying east).

    Scheduled arrival - scheduled departure - scheduled duration is the time zone change, modulo a day.
    """
    gap = _minutes(X["CRS_ARR_TIME"]) - _minutes(X["CRS_DEP_TIME"]) - X["CRS_ELAPSED_TIME"].to_numpy(dtype="float64")
    return np.round(((gap + 720) % 1440 - 720) / 60)


class DerivedFeatures(BaseEstimator, TransformerMixin):
    """Adds the columns of the chosen blocks and drops FL_DATE; the other columns pass unchanged."""

    def __init__(self, blocks: tuple[str, ...] | list[str] = (), smoothing: float = 20.0, min_flights: int = 10):
        """Store the params as given (sklearn convention); check() validates the blocks before training.

        smoothing: how many flights of the overall share a group's rate starts from.
        min_flights: fewer past flights on a route than this leaves SCHED_PADDING empty (NaN).
        """
        self.blocks = blocks
        self.smoothing = smoothing
        self.min_flights = min_flights

    def _keys_used(self) -> list[str]:
        """The groups the chosen blocks read from."""
        used = [b for b in self.blocks if b in RATE_BLOCKS]
        if "PADDING" in self.blocks:
            used.append("ROUTE")
        if "TRAFFIC" in self.blocks:
            used += ["ORIGIN", "DEST", "ROUTE"]
        return list(dict.fromkeys(used))

    def fit(self, X: pd.DataFrame, y: Any, actual_elapsed: Any = None, prior: pd.DataFrame | None = None) -> "DerivedFeatures":
        """Freeze the totals per group over every flight in prior and X. See fit_transform."""
        self.fit_transform(X, y, actual_elapsed, prior)
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None, actual_elapsed: Any = None,
                      prior: pd.DataFrame | None = None, **_: Any) -> pd.DataFrame:
        """The training rows' columns from the days before each row, and the frozen tables for transform.

        actual_elapsed: ACTUAL_ELAPSED_TIME of each row of X, for PADDING (history only).
        prior: earlier flights used only as history (the burn-in months), with the columns of X plus
        `target` and ACTUAL_ELAPSED_TIME. Their rows are not returned.
        """
        if y is None:
            raise ValueError("DerivedFeatures needs the labels to count the history")
        history = X if prior is None else pd.concat([prior[X.columns], X], ignore_index=True)
        outcomes = _outcomes(y, actual_elapsed, len(X))
        if prior is not None:
            prior_actual = prior.get(HISTORY_ONLY)
            outcomes = np.vstack([_outcomes(prior["target"], prior_actual, len(prior)), outcomes])
        days = _day_numbers(history[DATE])
        keys = _key_frame(history)
        own = slice(len(history) - len(X), None)               # the rows of X, after the prior

        # Overall totals and number of days, before each row's day
        unique_days, day_index = np.unique(days, return_inverse=True)
        daily = _sums(day_index, len(unique_days), outcomes)
        overall_before = (np.cumsum(daily, axis=0) - daily)[day_index[own]]
        days_before = day_index[own].astype("float64")

        groups_before, self.tables_ = {}, {}
        for name in self._keys_used():
            codes, values = _group_codes(keys, list(KEYS[name]))
            groups_before[name] = _counts_before_each_day(codes, day_index, len(unique_days), outcomes)[own]
            self.tables_[name] = {"keys": values, "totals": _sums(codes, len(values[0]), outcomes)}
        self.overall_ = outcomes.sum(axis=0)
        self.n_days_ = float(len(unique_days))
        self.columns_out_ = output_columns(list(self.blocks))
        return self._assemble(X, groups_before, overall_before, days_before)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """The columns from the frozen tables: every flight they hold is before the flights of X.

        A group never seen in history counts as zero flights, so its rate is the overall share.
        """
        keys = _key_frame(X, as_text=True)
        groups = {}
        for name, table in self.tables_.items():
            known = pd.MultiIndex.from_arrays(table["keys"], names=list(KEYS[name]))
            position = known.get_indexer(pd.MultiIndex.from_frame(keys[list(KEYS[name])]))
            values = np.vstack([table["totals"], np.zeros(len(STATS))])  # last row: unseen group
            groups[name] = values[position]                              # -1 picks the last row
        overall = np.broadcast_to(self.overall_, (len(X), len(STATS)))
        return self._assemble(X, groups, overall, np.full(len(X), self.n_days_))

    def _assemble(self, X: pd.DataFrame, groups: dict[str, np.ndarray], overall: np.ndarray,
                  n_days: np.ndarray) -> pd.DataFrame:
        """X without FL_DATE plus the block columns, from per-row history totals (STATS order)."""
        n, late, severe, actual = range(len(STATS))
        with np.errstate(divide="ignore", invalid="ignore"):
            overall_late = overall[:, late] / overall[:, n]            # NaN when there is no history yet
            overall_severe = overall[:, severe] / overall[:, n]
            new: dict[str, np.ndarray] = {}
            for block in self.blocks:
                if block in RATE_BLOCKS:
                    g, m = groups[block], self.smoothing
                    new[f"{block}_DELAY_RATE"] = (g[:, late] + m * overall_late) / (g[:, n] + m)
                    new[f"{block}_SEVERE_RATE"] = (g[:, severe] + m * overall_severe) / (g[:, n] + m)
                elif block == "PADDING":
                    route = groups["ROUTE"]
                    mean_actual = np.where(route[:, n] >= self.min_flights, route[:, actual] / route[:, n], np.nan)
                    new["SCHED_PADDING"] = X["CRS_ELAPSED_TIME"].to_numpy(dtype="float64") - mean_actual
                elif block == "TRAFFIC":
                    for name in ("ORIGIN", "DEST", "ROUTE"):
                        new[f"{name}_DAILY_FLIGHTS"] = np.where(n_days > 0, groups[name][:, n] / n_days, np.nan)
                elif block == "HOLIDAY":
                    new["DAYS_TO_HOLIDAY"] = _holiday_distance(_day_numbers(X[DATE]))
                elif block == "TZ_SHIFT":
                    new["TZ_SHIFT"] = _tz_shift(X)
        out = X.drop(columns=[DATE]).reset_index(drop=True)
        added = pd.DataFrame({col: np.asarray(values, dtype="float64") for col, values in new.items()})
        return pd.concat([out, added], axis=1)
