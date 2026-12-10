"""Which flights each check looks at: the last 7 whole flight dates (D-015, notebooks/03_live_logs.ipynb).

The leaderboard replays the flights in order of date, so the newest date in the logs is still
arriving and only the dates before it are complete. A window of a few hours would mix morning and
evening flights; a window of whole dates compares like with like.

- Drift window: the last 7 complete dates. Drift needs no label, so it is up to date.
- Performance window: up to 7 complete dates, the last ones with at least 95% of their labels. Labels
  arrive up to 10 hours after the prediction, so the newest complete dates are usually still
  waiting; scoring them early would score the flights whose outcome happened to come first. It
  starts with a single date, so there is a score from the first labeled date on; the job publishes
  how many dates it holds, and the alerts wait for all 7.
"""

from datetime import date

import pandas as pd

WINDOW_DATES = 7            # D-015: 7 whole flight dates, sliding one date at a time
MIN_LABELED_SHARE = 0.95    # share of a date's flights that must have their label to score it


def complete_dates(flights: pd.DataFrame) -> list[date]:
    """The flight dates before the newest one, which is still arriving, oldest first."""
    dates = sorted(flights["FL_DATE"].dropna().unique())
    return dates[:-1]


def labeled_dates(flights: pd.DataFrame, min_share: float = MIN_LABELED_SHARE) -> list[date]:
    """The complete dates on which at least `min_share` of the flights have their label, oldest first."""
    complete = flights[flights["FL_DATE"].isin(complete_dates(flights))]
    share = complete["label"].notna().groupby(complete["FL_DATE"]).mean()
    return sorted(share[share >= min_share].index)


def last_dates(flights: pd.DataFrame, dates: list[date], n: int = WINDOW_DATES) -> pd.DataFrame:
    """The flights of the last `n` of `dates` (of all of them when there are fewer)."""
    return flights[flights["FL_DATE"].isin(dates[-n:])]


def drift_window(flights: pd.DataFrame, n: int = WINDOW_DATES) -> pd.DataFrame:
    """The flights of the last `n` complete dates, with or without label. Empty while there are fewer:
    PSI on a few dates alarms on normal data (a single date has a single weekday, D-015)."""
    dates = complete_dates(flights)
    return last_dates(flights, dates, n) if len(dates) >= n else flights.iloc[0:0]


def performance_window(flights: pd.DataFrame, n: int = WINDOW_DATES,
                       min_share: float = MIN_LABELED_SHARE) -> pd.DataFrame:
    """The labeled flights of the last `n` complete dates with (almost) all their labels, or of fewer dates."""
    window = last_dates(flights, labeled_dates(flights, min_share), n)
    return window[window["label"].notna()]
