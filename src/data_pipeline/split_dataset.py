from __future__ import annotations

import pandas as pd

from load_data import load_data

def _ordered_by_date(df: pd.DataFrame) -> tuple[pd.DataFrame, list[pd.Timestamp]]:
    """Return a copy of the dataset ordered by FL_DATE and a list of unique dates."""
    if "FL_DATE" not in df.columns:
        raise ValueError("The dataset must contain FL_DATE for a temporal split")

    ordered = df.copy()
    # Add a temporary column "_split_date" for sorting by date, then drop it after sorting
    ordered["_split_date"] = pd.to_datetime(
        ordered["FL_DATE"],
        format="%m/%d/%Y %I:%M:%S %p",
        errors="raise",
    ).dt.normalize() # Remove time component, keep only date, crucial to ensure every flight on the same day stay together in the same split
    # Sort by the temporary column "_split_date" to ensure chronological order
    ordered = ordered.sort_values("_split_date", kind="stable").reset_index(drop=True)
    # Get the unique dates in chronological order
    dates = ordered["_split_date"].drop_duplicates().tolist()
    return ordered, dates


def _select_dates(ordered: pd.DataFrame,dates: list[pd.Timestamp],) -> pd.DataFrame:
    """Return a copy of the dataset containing only the specified dates."""
    return (
        ordered[ordered["_split_date"].isin(set(dates))]
        .drop(columns="_split_date")
        .reset_index(drop=True)
    )


def dataset_expanding_window_splits(df: pd.DataFrame,n_folds: int = 3,test_ratio: float = 0.15,
) -> tuple[list[tuple[pd.DataFrame, pd.DataFrame]], pd.DataFrame]:
    """Create expanding-window train/validation folds and a fixed final test split."""
    if n_folds < 1:
        raise ValueError("n_folds must be at least 1")
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be between 0 and 1")

    ordered, dates = _ordered_by_date(df)
    test_start = int(len(dates) * (1 - test_ratio))
    development_dates = dates[:test_start]
    test_dates = dates[test_start:]

    if len(development_dates) < n_folds + 1 or not test_dates:
        raise ValueError(
            "The dataset does not contain enough dates for the requested splits."
        )

    # Calculate the boundaries for the expanding windows.
    # With n_folds=3, we need four blocks: three validation blocks
    # and the initial training block.
    boundaries = []
    total_blocks = n_folds + 1

    # We need one boundary at the start of every block and one at the end.
    # For 80 development dates and four blocks, this gives:
    # boundaries = [0, 20, 40, 60, 80].
    for index in range(total_blocks + 1):
        # index is a position between 0 and total_blocks, hence the + 1. The boundary
        # is the corresponding position in development_dates.
        boundary = int(
            len(development_dates) * index / total_blocks
        )
        boundaries.append(boundary)
        
    folds = []
    # The final test set is not included here; it starts after the last
    # development date.
    # Fold 1: train [0:20], validation [20:40]
    # Fold 2: train [0:40], validation [40:60]
    # Fold 3: train [0:60], validation [60:80]
    for fold in range(n_folds):
        train_dates = development_dates[:boundaries[fold + 1]]
        validation_dates = development_dates[
            boundaries[fold + 1] : boundaries[fold + 2]
        ]
        folds.append(
            (
                _select_dates(ordered, train_dates),
                _select_dates(ordered, validation_dates),
            )
        )

    return folds, _select_dates(ordered, test_dates)

def dataset_blocked_time_series_splits(df: pd.DataFrame,n_folds: int = 3,test_ratio: float = 0.15,
) -> tuple[list[tuple[pd.DataFrame, pd.DataFrame]], pd.DataFrame]:
    """Create blocked time series train/validation folds and a fixed final test split."""
    if n_folds < 1:
        raise ValueError("n_folds must be at least 1")
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be between 0 and 1")

    ordered, dates = _ordered_by_date(df)
    test_start = int(len(dates) * (1 - test_ratio))
    development_dates = dates[:test_start]
    test_dates = dates[test_start:]

    if len(development_dates) < 2 * n_folds or not test_dates:
        raise ValueError(
            "The dataset does not contain enough dates for the requested splits."
        )

    # A blocked fold uses two consecutive blocks: one for training and one
    # for validation. Therefore, n_folds requires 2 * n_folds blocks.
    #
    # Boundaries are positions in development_dates, not dates themselves.
    # The formula divides the development dates into 2 * n_folds blocks.
    # For n_folds=3 and 120 development dates:
    #   total_blocks = 2 * 3 = 6
    #   boundaries = [0, 20, 40, 60, 80, 100, 120]
    #
    # Each pair of consecutive boundaries defines one block. The first
    # block in each pair is training and the second is validation.
    boundaries = []
    total_blocks = 2 * n_folds

    for index in range(total_blocks + 1):
        boundary = int(len(development_dates) * index / total_blocks)
        boundaries.append(boundary)
        
    folds = []
    # Using the example above:
    #   Fold 1: train [0:20],   validation [20:40]
    #   Fold 2: train [40:60],  validation [60:80]
    #   Fold 3: train [80:100], validation [100:120]
    # The fixed final test set is not included in these boundaries.
    for fold in range(n_folds):
        train_dates = development_dates[boundaries[fold*2]:boundaries[(fold*2)+1]]
        validation_dates = development_dates[
            boundaries[(fold*2)+1] : boundaries[(fold*2)+2]
        ]
        folds.append(
            (
                _select_dates(ordered, train_dates),
                _select_dates(ordered, validation_dates),
            )
        )

    return folds, _select_dates(ordered, test_dates)

def dataset_fixed_splits(
    df,
    train_ratio= 0.70,
    validation_ratio= 0.15,
    test_ratio= 0.15,
    ):
    total_ratio = train_ratio + validation_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-9:
        raise ValueError("train_ratio + validation_ratio + test_ratio must equal 1.0")
    
    """Split chronologically into train, validation, and test partitions."""
    ordered, dates = _ordered_by_date(df)

    # Calculate the indices for the splits based on the ratios
    train_date_end = int(len(dates) * train_ratio)
    validation_date_end = train_date_end + int(len(dates) * validation_ratio)

    train_dates = dates[:train_date_end]
    validation_dates = dates[train_date_end:validation_date_end]
    test_dates = dates[validation_date_end:]

    # Check if any of the partitions are empty
    if not train_dates or not validation_dates or not test_dates:
        raise ValueError("The split ratios leave an empty temporal partition.")

    return (
        _select_dates(ordered, train_dates),
        _select_dates(ordered, validation_dates),
        _select_dates(ordered, test_dates),
    )


if __name__ == "__main__":
    df = load_data()
    #train, validation, test = dataset_fixed_splits(df)
    #folds, test = dataset_expanding_window_splits(df)
    folds, test = dataset_blocked_time_series_splits(df)
    for fold_number, (train, validation) in enumerate(folds, start=1):
        print(f"Fold {fold_number}:")
        print(f"  train:      {len(train):,} rows ({len(train) / len(df):.1%})")
        print(f"  validation: {len(validation):,} rows "f"({len(validation) / len(df):.1%})")
        print(
            "  date ranges:",
            f"train={train.FL_DATE.iloc[0]}..{train.FL_DATE.iloc[-1]}",
            f"validation={validation.FL_DATE.iloc[0]}..{validation.FL_DATE.iloc[-1]}",
        )

    print(
        f"Fixed test: {len(test):,} rows ({len(test) / len(df):.1%})",
        f"dates={test.FL_DATE.iloc[0]}..{test.FL_DATE.iloc[-1]}",
    )