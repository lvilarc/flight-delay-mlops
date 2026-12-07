"""How a feature becomes a distribution, and how far two distributions are apart (D-015).

The same functions build the training reference (src/monitoring/reference.py) and the current
window of the monitoring job, so both sides are always cut the same way. They come from
notebooks/02_drift_exploration.ipynb, where the choices below were measured.

A distribution is a dict {bin label: share of flights}, with string labels so it can be saved
as JSON and compared with a distribution read back from it.
"""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

# The 10 drift features and how each one is cut into bins. MONTH and DAY_OF_MONTH are left out:
# their distribution is set by the calendar, not by the flights (D-015).
#   value:  one bin per value (carriers, airports, states, weekday)
#   hour:   scheduled hhmm time -> hour of the day, 24 bins
#   decile: continuous values -> 10 bins with 10% of the reference each
BINNING: dict[str, str] = {
    "CRS_DEP_TIME": "hour",
    "CRS_ARR_TIME": "hour",
    "CRS_ELAPSED_TIME": "decile",
    "DISTANCE": "decile",
    "OP_UNIQUE_CARRIER": "value",
    "ORIGIN": "value",
    "DEST": "value",
    "ORIGIN_STATE_ABR": "value",
    "DEST_STATE_ABR": "value",
    "DAY_OF_WEEK": "value",
}

EPSILON = 1e-4      # share given to an empty bin, so the log in the PSI stays finite


def decile_edges(reference: pd.Series) -> list[float]:
    """The inner edges that put 10% of the reference in each bin.

    Only the 9 inner edges are kept: the first and last bins are open, so a value outside the
    reference range still falls in one of them. Repeated deciles are merged, which can leave
    fewer than 10 bins.
    """
    return [float(edge) for edge in np.unique(reference.dropna().quantile(np.linspace(0.1, 0.9, 9)))]


def to_bins(values: pd.Series, how: str, edges: Sequence[float] | None = None) -> pd.Series:
    """The bin label of each flight, as a string. Nulls stay null: they are counted apart.

    `edges` (from decile_edges on the reference) is required for "decile"; the label is the
    bin's position, "0" for the lowest.
    """
    values = values.dropna()
    if how == "value":
        return values.astype(str)
    if how == "hour":
        # hhmm // 100 is the hour; % 24 turns a midnight written as 2400 into 0
        return (values.astype(int) // 100 % 24).astype(str)
    if how == "decile":
        if edges is None:
            raise ValueError("decile bins need the reference edges")
        bounds = [-np.inf, *edges, np.inf]
        return pd.Series(pd.cut(values, bounds, labels=False), index=values.index).astype(int).astype(str)
    raise ValueError(f"Unknown binning {how!r}, expected value, hour or decile")


def shares(labels: pd.Series) -> dict[str, float]:
    """Share of flights per bin label. Empty input gives an empty distribution."""
    return {str(label): float(share) for label, share in labels.value_counts(normalize=True).sort_index().items()}


def psi(reference: Mapping[str, float], current: Mapping[str, float], eps: float = EPSILON) -> float:
    """Population Stability Index: sum of (cur - ref) * ln(cur / ref) over every bin.

    A bin present on one side only counts as 0 on the other side, then raised to eps, so a value
    that appears or disappears adds to the PSI instead of being ignored.
    """
    labels = sorted(set(reference) | set(current))
    ref = np.array([max(reference.get(label, 0.0), eps) for label in labels])
    cur = np.array([max(current.get(label, 0.0), eps) for label in labels])
    return float(np.sum((cur - ref) * np.log(cur / ref)))
