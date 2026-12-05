"""splits.py: the fold, final-train and test dates of each strategy, without any data."""

from datetime import date, timedelta

import pytest

from src.training import splits

DAYS = (date(2022, 1, 1), date(2023, 12, 31))       # the raw data: 2022 and 2023, 730 days


def d(text):
    """A date from YYYY-MM-DD."""
    return date.fromisoformat(text)


def test_expanding_matches_the_d009_folds():
    """Three folds over the 620 development days (85%): the training window grows, validation blocks are equal."""
    plan = splits.make_plan("expanding", DAYS, n_folds=3, test_ratio=0.15)
    assert [(f.train, f.validation) for f in plan.folds] == [
        ((d("2022-01-01"), d("2022-06-04")), (d("2022-06-05"), d("2022-11-06"))),
        ((d("2022-01-01"), d("2022-11-06")), (d("2022-11-07"), d("2023-04-10"))),
        ((d("2022-01-01"), d("2023-04-10")), (d("2023-04-11"), d("2023-09-12"))),
    ]
    assert plan.final_train == (d("2022-01-01"), d("2023-09-12"))
    assert plan.test == (d("2023-09-13"), d("2023-12-31"))


def test_blocked_matches_the_d009_folds():
    """Three folds over six consecutive blocks: train on one block, validate on the next."""
    plan = splits.make_plan("blocked", DAYS, n_folds=3, test_ratio=0.15)
    assert [(f.train, f.validation) for f in plan.folds] == [
        ((d("2022-01-01"), d("2022-04-13")), (d("2022-04-14"), d("2022-07-25"))),
        ((d("2022-07-26"), d("2022-11-06")), (d("2022-11-07"), d("2023-02-17"))),
        ((d("2023-02-18"), d("2023-05-31")), (d("2023-06-01"), d("2023-09-12"))),
    ]
    assert plan.final_train == (d("2022-01-01"), d("2023-09-12"))
    assert plan.test == (d("2023-09-13"), d("2023-12-31"))


@pytest.mark.parametrize("strategy", ["expanding", "blocked"])
@pytest.mark.parametrize("n_folds", [2, 3, 5])
def test_no_day_leaks_between_parts(strategy, n_folds):
    """Validation starts the day after its training ends, and nothing the folds or final model use reaches the test."""
    plan = splits.make_plan(strategy, DAYS, n_folds, test_ratio=0.15)
    assert len(plan.folds) == n_folds
    for fold in plan.folds:
        assert fold.train[0] <= fold.train[1]
        assert fold.validation[0] == fold.train[1] + timedelta(days=1)
        assert fold.validation[1] < plan.test[0]
    assert plan.development == plan.final_train
    assert plan.test[0] == plan.final_train[1] + timedelta(days=1)
    assert plan.test[1] == DAYS[1]


def test_calendar_is_the_fixed_holdout():
    """One fold, 2022 vs 2023 Jan-Jun; the registered model is the fold's, so development stops at June."""
    plan = splits.make_plan("calendar", DAYS, n_folds=3, test_ratio=0.15)
    assert plan.folds == (splits.Fold((d("2022-01-01"), d("2022-12-31")), (d("2023-01-01"), d("2023-06-30"))),)
    assert plan.final_train == (d("2022-01-01"), d("2022-12-31"))
    assert plan.development == (d("2022-01-01"), d("2023-06-30"))
    assert plan.test == (d("2023-07-01"), d("2023-12-31"))


def test_data_cutoff_accepts_approved_period():
    assert splits.validate_data_cutoff(DAYS, d("2023-12-31")) == DAYS


def test_data_cutoff_rejects_newer_raw_data():
    with pytest.raises(ValueError, match="after configured split.data_end"):
        splits.validate_data_cutoff((DAYS[0], d("2024-01-31")), d("2023-12-31"))


@pytest.mark.parametrize(("strategy", "n_folds", "test_ratio", "message"), [
    ("positional", 3, 0.15, "expected one of"),
    ("expanding", 1, 0.15, "at least 2"),
    ("blocked", 3, 0.0, "between 0 and 1"),
    ("expanding", 3, 1.0, "between 0 and 1"),
])
def test_invalid_plans_are_rejected(strategy, n_folds, test_ratio, message):
    """Unknown strategies, a single fold and test ratios outside (0, 1) fail with a clear message."""
    with pytest.raises(ValueError, match=message):
        splits.make_plan(strategy, DAYS, n_folds, test_ratio)


def test_too_few_days_for_the_folds_is_rejected():
    """Each block needs at least one day."""
    with pytest.raises(ValueError, match="not enough"):
        splits.make_plan("blocked", (date(2022, 1, 1), date(2022, 1, 7)), n_folds=4, test_ratio=0.15)
