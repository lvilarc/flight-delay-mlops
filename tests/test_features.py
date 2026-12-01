"""Derived features (D-018): strict past in training, frozen tables after, and the row-level blocks."""

import numpy as np
import pandas as pd
import pytest

from src.training import features
from src.training.features import DerivedFeatures
from src.training.labels import CLASSES

INPUTS = ["FL_DATE", "OP_UNIQUE_CARRIER", "ORIGIN", "DEST", "CRS_DEP_TIME", "CRS_ARR_TIME", "CRS_ELAPSED_TIME"]


def fake_flights(n: int, seed: int, first_day: str = "2022-03-01", n_days: int = 20) -> pd.DataFrame:
    """Random flights over a few days and airports, with labels and actual durations, sorted by day."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "FL_DATE": pd.Timestamp(first_day) + pd.to_timedelta(rng.integers(0, n_days, n), unit="D"),
        "OP_UNIQUE_CARRIER": pd.Categorical(rng.choice(["AA", "DL"], n)),
        "ORIGIN": pd.Categorical(rng.choice(["ATL", "DFW", "ORD"], n)),
        "DEST": pd.Categorical(rng.choice(["LAX", "SEA"], n)),
        "CRS_DEP_TIME": rng.choice([700, 1230, 1815], n),
        "CRS_ARR_TIME": rng.choice([930, 1500, 2105], n),
        "CRS_ELAPSED_TIME": rng.uniform(100, 300, n),
        "ACTUAL_ELAPSED_TIME": rng.uniform(90, 320, n),
        "target": pd.Categorical(rng.choice(CLASSES, n, p=[0.6, 0.25, 0.15]), categories=CLASSES),
    })
    return frame.sort_values("FL_DATE", kind="stable").reset_index(drop=True)


def reference_rate(history: pd.DataFrame, row: pd.Series, columns: list[str], label_test, smoothing: float) -> float:
    """The smoothed rate of one row, computed straight from the definition on the earlier days only."""
    past = history[history.FL_DATE < row.FL_DATE]
    group = past[np.logical_and.reduce([past[c] == row[c] for c in columns])]
    overall = label_test(past.target).mean()
    return (label_test(group.target).sum() + smoothing * overall) / (len(group) + smoothing)


def with_hours(frame: pd.DataFrame) -> pd.DataFrame:
    """The frame plus DEP_HOUR and ARR_HOUR, as the ORIGIN_HOUR and DEST_HOUR groups use them."""
    return frame.assign(DEP_HOUR=frame.CRS_DEP_TIME // 100 % 24, ARR_HOUR=frame.CRS_ARR_TIME // 100 % 24)


@pytest.fixture
def split():
    """Burn-in flights (history only) and the later training flights."""
    prior = fake_flights(150, seed=1, first_day="2022-01-01", n_days=30)
    train = fake_flights(200, seed=2)
    return prior, train


def fit_all(prior: pd.DataFrame, train: pd.DataFrame, **params) -> tuple[DerivedFeatures, pd.DataFrame]:
    """A DerivedFeatures with every block, fitted on train with prior as history, and its training output."""
    step = DerivedFeatures(list(features.BLOCKS), **params)
    out = step.fit_transform(train[INPUTS], train.target, train.ACTUAL_ELAPSED_TIME, prior)
    return step, out


@pytest.mark.parametrize("block", features.RATE_BLOCKS)
def test_training_rates_match_the_definition_on_earlier_days(split, block):
    """Each training row's rates equal a direct count over the days strictly before its own day."""
    prior, train = split
    _, out = fit_all(prior, train, smoothing=5)
    history = with_hours(pd.concat([prior, train], ignore_index=True))
    rows = with_hours(train)
    columns = list(features.KEYS[block])
    for i in [0, 37, 120, 199]:
        delayed = reference_rate(history, rows.iloc[i], columns, lambda t: t != "on_time", 5)
        severe = reference_rate(history, rows.iloc[i], columns, lambda t: t == "severe_delay", 5)
        assert out[f"{block}_DELAY_RATE"].iloc[i] == pytest.approx(delayed)
        assert out[f"{block}_SEVERE_RATE"].iloc[i] == pytest.approx(severe)


def test_a_day_never_sees_its_own_or_later_outcomes(split):
    """Changing the labels and actual times of one day changes no training row on that day or before it,
    and does change rows after it: strict past, no own label."""
    prior, train = split
    _, before = fit_all(prior, train)
    day = train.FL_DATE.iloc[100]
    changed = train.copy()
    on_day = changed.FL_DATE == day
    changed.loc[on_day, "target"] = "severe_delay"
    changed.loc[on_day, "ACTUAL_ELAPSED_TIME"] = 999.0
    _, after = fit_all(prior, changed)

    learned = [c for c in features.output_columns(list(features.BLOCKS)) if c not in ("DAYS_TO_HOLIDAY", "TZ_SHIFT")]
    up_to_day = (train.FL_DATE <= day).to_numpy()
    pd.testing.assert_frame_equal(before.loc[up_to_day, learned], after.loc[up_to_day, learned])
    assert not before.loc[~up_to_day, learned].equals(after.loc[~up_to_day, learned])


def test_prior_rows_are_history_only(split):
    """The burn-in flights feed the first training rows' history but are not returned."""
    prior, train = split
    _, out = fit_all(prior, train)
    assert len(out) == len(train)
    assert out["ROUTE_DELAY_RATE"].notna().all()                 # the first training day already has a past
    _, without_prior = fit_all(None, train)
    assert without_prior["ROUTE_DELAY_RATE"].iloc[0] != without_prior["ROUTE_DELAY_RATE"].iloc[0]  # NaN: no past


def test_transform_reads_the_frozen_totals_of_every_fitted_flight(split):
    """After fit, a flight gets the rate over all prior + training flights, and unseen groups the overall share."""
    prior, train = split
    step, _ = fit_all(prior, train, smoothing=5)
    history = pd.concat([prior, train], ignore_index=True)
    new = pd.DataFrame({
        "FL_DATE": ["2025-05-15", "2025-05-15"], "OP_UNIQUE_CARRIER": ["AA", "AA"],
        "ORIGIN": ["ATL", "BOS"], "DEST": ["LAX", "LAX"],               # BOS never seen
        "CRS_DEP_TIME": [700, 700], "CRS_ARR_TIME": [930, 930], "CRS_ELAPSED_TIME": [250.0, 250.0],
    })
    out = step.transform(new)

    delayed = history.target != "on_time"
    route = (history.ORIGIN == "ATL") & (history.DEST == "LAX")
    expected = (delayed[route].sum() + 5 * delayed.mean()) / (route.sum() + 5)
    assert out["ROUTE_DELAY_RATE"].iloc[0] == pytest.approx(expected)
    assert out["ROUTE_DELAY_RATE"].iloc[1] == pytest.approx(delayed.mean())
    assert out["SCHED_PADDING"].iloc[0] == pytest.approx(250 - history.ACTUAL_ELAPSED_TIME[route].mean())
    assert np.isnan(out["SCHED_PADDING"].iloc[1])                 # unseen route: fewer than min_flights
    n_days = history.FL_DATE.nunique()
    assert out["ROUTE_DAILY_FLIGHTS"].iloc[0] == pytest.approx(route.sum() / n_days)
    assert out["ORIGIN_DAILY_FLIGHTS"].iloc[1] == 0.0
    assert "FL_DATE" not in out


def test_padding_needs_min_flights(split):
    """A route with fewer past flights than min_flights has no SCHED_PADDING."""
    prior, train = split
    _, out = fit_all(prior, train, min_flights=10_000)
    assert out["SCHED_PADDING"].isna().all()


def test_holiday_distance_and_time_zone_shift():
    """Days to the nearest federal holiday (signed, capped) and the hours of time zone change."""
    rows = pd.DataFrame({
        "FL_DATE": ["2023-11-21", "2023-11-26", "2023-08-10", "2023-07-04"],   # Thanksgiving = 2023-11-23
        "CRS_DEP_TIME": [800, 800, 800, 2300],
        "CRS_ARR_TIME": [1630, 1000, 905, 105],
        "CRS_ELAPSED_TIME": [330.0, 300.0, 65.0, 185.0],
    })
    step = DerivedFeatures(["HOLIDAY", "TZ_SHIFT"]).fit(rows, ["on_time"] * 4)
    out = step.transform(rows)
    assert list(out["DAYS_TO_HOLIDAY"]) == [-2, 3, 15, 0]
    # LAX->JFK eastbound +3, JFK->LAX westbound -3, same zone 0, across midnight -1 (e.g. ORD->DEN)
    assert list(out["TZ_SHIFT"]) == [3, -3, 0, -1]


@pytest.mark.parametrize(("blocks", "message"), [
    (["ROUTES"], "unknown"),
    (["ROUTE", "ROUTE"], "twice"),
    (["CARRIER_ORIGIN"], "OP_UNIQUE_CARRIER"),
])
def test_check_rejects_bad_blocks(blocks, message):
    """Unknown or repeated blocks, or a block whose raw columns are not features, fail before training."""
    with pytest.raises(ValueError, match=message):
        features.check(blocks, ["ORIGIN", "DEST"])
