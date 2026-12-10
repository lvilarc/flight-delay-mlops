"""Point-in-time historical features for offline experiments.

For a flight on date D, the aggregates use only labeled flights from dates before D. This models
the leaderboard's date-ordered stream, where labels are delivered after a flight date is complete.
"""

from typing import Final

import numpy as np
import pandas as pd

GROUP_COLUMNS: Final = {
    "origin": "ORIGIN",
    "destination": "DEST",
    "carrier": "OP_UNIQUE_CARRIER",
}
WINDOW_DAYS: Final = {"all": None, "7d": 7, "30d": 30}
STAT_COLUMNS: Final = ("flight_count", "delay_sum", "delayed_count", "severe_count")
DELAY_COLUMN: Final = "ARR_DELAY"
DATE_COLUMN: Final = "FL_DATE"
SMOOTHING: Final = 20.0
_GROUP_KEY: Final = "_history_group"
_DAY_KEY: Final = "_history_day"


def feature_columns(group: str, window: str) -> list[str]:
    """Names of the three aggregates produced for one entity and time window."""
    _validate_options(group, window)
    prefix = GROUP_COLUMNS[group].replace("OP_UNIQUE_CARRIER", "CARRIER")
    return [
        f"HIST_{prefix}_MEAN_ARR_DELAY_{window.upper()}",
        f"HIST_{prefix}_DELAY_RATE_15_{window.upper()}",
        f"HIST_{prefix}_SEVERE_RATE_60_{window.upper()}",
    ]


def build_features(
    frame: pd.DataFrame,
    group: str,
    window: str,
    smoothing: float = SMOOTHING,
) -> pd.DataFrame:
    """Return historical delay statistics aligned to `frame`, without exposing raw outcomes.

    The mean is the signed mean of ARR_DELAY in minutes, so early arrivals remain negative.
    Rates count flights with ARR_DELAY >= 15 and >= 60 minutes. For rolling windows, the interval
    is the previous 7 or 30 complete FL_DATE days, excluding the current date. Sparse group
    estimates are shrunk toward the overall historical statistic using `smoothing` virtual flights.
    """
    _validate_options(group, window)
    if not np.isfinite(smoothing) or smoothing < 0:
        raise ValueError("smoothing must be a finite, non-negative number")
    missing = sorted(
        {DATE_COLUMN, DELAY_COLUMN, GROUP_COLUMNS[group]} - set(frame.columns)
    )
    if missing:
        raise ValueError(f"Missing columns for historical features: {missing}")
    if frame[DELAY_COLUMN].isna().any():
        raise ValueError(
            f"{DELAY_COLUMN} must be present for every historical-feature row"
        )
    if frame.empty:
        return pd.DataFrame(
            index=frame.index, columns=feature_columns(group, window), dtype="float64"
        )

    delays = pd.to_numeric(frame[DELAY_COLUMN], errors="raise").to_numpy(
        dtype="float64"
    )
    group_values = frame[GROUP_COLUMNS[group]].astype("category")
    if "__MISSING__" not in group_values.cat.categories:
        group_values = group_values.cat.add_categories(["__MISSING__"])
    group_values = group_values.fillna("__MISSING__")
    events = pd.DataFrame(
        {
            _GROUP_KEY: pd.Categorical(group_values),
            _DAY_KEY: pd.to_datetime(frame[DATE_COLUMN]).dt.normalize().to_numpy(),
            "flight_count": np.ones(len(frame), dtype="int64"),
            "delay_sum": delays,
            "delayed_count": (delays >= 15).astype("int64"),
            "severe_count": (delays >= 60).astype("int64"),
        }
    )
    group_daily = (
        events.groupby(
            [_GROUP_KEY, _DAY_KEY], as_index=False, sort=False, observed=True
        )[list(STAT_COLUMNS)]
        .sum()
        .sort_values([_GROUP_KEY, _DAY_KEY], kind="stable")
        .reset_index(drop=True)
    )

    days_in_window = WINDOW_DAYS[window]
    if days_in_window is None:
        group_prior = group_daily[[_GROUP_KEY, _DAY_KEY]].copy()
        cumulative = group_daily.groupby(_GROUP_KEY, sort=False)[
            list(STAT_COLUMNS)
        ].cumsum()
        group_prior[list(STAT_COLUMNS)] = (
            cumulative.groupby(group_daily[_GROUP_KEY], sort=False)
            .shift(1)
            .fillna(0)
            .to_numpy()
        )
    else:
        group_prior = (
            group_daily.set_index(_DAY_KEY)
            .groupby(_GROUP_KEY, sort=False)[list(STAT_COLUMNS)]
            .rolling(f"{days_in_window}D", closed="left", min_periods=1)
            .sum()
            .reset_index()
        )
        group_prior[list(STAT_COLUMNS)] = group_prior[list(STAT_COLUMNS)].fillna(0)

    global_daily = (
        events.groupby(_DAY_KEY, sort=True, observed=True)[list(STAT_COLUMNS)]
        .sum()
        .sort_index()
    )
    global_prior = global_daily.cumsum().shift(1).fillna(0)
    global_sums = global_prior.reindex(
        pd.DatetimeIndex(group_prior[_DAY_KEY])
    ).to_numpy(dtype="float64")
    group_sums = group_prior[list(STAT_COLUMNS)].to_numpy(dtype="float64")

    group_count, group_delay, group_delayed, group_severe = group_sums.T
    global_count, global_delay, global_delayed, global_severe = global_sums.T

    mean_delay = _smoothed_stat(
        group_delay, group_count, global_delay, global_count, smoothing
    )
    delay_rate = _smoothed_stat(
        group_delayed, group_count, global_delayed, global_count, smoothing
    )
    severe_rate = _smoothed_stat(
        group_severe, group_count, global_severe, global_count, smoothing
    )

    lookup = group_prior[[_GROUP_KEY, _DAY_KEY]].copy()
    names = feature_columns(group, window)
    lookup[names[0]] = mean_delay
    lookup[names[1]] = delay_rate
    lookup[names[2]] = severe_rate

    lookup_index = pd.MultiIndex.from_frame(lookup[[_GROUP_KEY, _DAY_KEY]])
    row_index = pd.MultiIndex.from_arrays([events[_GROUP_KEY], events[_DAY_KEY]])
    positions = lookup_index.get_indexer(row_index)
    if (positions < 0).any():
        raise RuntimeError(
            "Historical statistics could not be aligned to every input flight"
        )

    return pd.DataFrame(
        lookup[names].to_numpy(dtype="float64")[positions],
        index=frame.index,
        columns=names,
    )


def _smoothed_stat(
    group_sum: np.ndarray,
    group_count: np.ndarray,
    global_sum: np.ndarray,
    global_count: np.ndarray,
    smoothing: float,
) -> np.ndarray:
    """Shrink a group's statistic toward the cumulative overall statistic available before its day."""
    global_value = np.full(len(global_count), np.nan, dtype="float64")
    np.divide(global_sum, global_count, out=global_value, where=global_count > 0)

    denominator = group_count + smoothing
    values = np.full(len(group_count), np.nan, dtype="float64")
    valid = denominator > 0
    values[valid] = (group_sum[valid] + smoothing * global_value[valid]) / denominator[
        valid
    ]

    unseen_with_history = (group_count == 0) & (global_count > 0)
    values[unseen_with_history] = global_value[unseen_with_history]
    return values


def _validate_options(group: str, window: str) -> None:
    if group not in GROUP_COLUMNS:
        raise ValueError(f"group must be one of {sorted(GROUP_COLUMNS)}, got {group!r}")
    if window not in WINDOW_DAYS:
        raise ValueError(f"window must be one of {sorted(WINDOW_DAYS)}, got {window!r}")
