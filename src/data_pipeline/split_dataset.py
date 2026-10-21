from __future__ import annotations

import pandas as pd

from load_data import load_data


def split_dataset(
    df,
    train_ratio= 0.70,
    validation_ratio= 0.15,
    test_ratio= 0.15,
    ):
    total_ratio = train_ratio + validation_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-9:
        raise ValueError("train_ratio + validation_ratio + test_ratio must equal 1.0")
    
    """Split chronologically into train, validation, and test partitions."""
    if "FL_DATE" not in df.columns:
        raise ValueError("The dataset must contain FL_DATE for a temporal split")

    # Sort by calendar date, then split only between complete dates.
    ordered = df.copy()
    ordered["_split_date"] = pd.to_datetime(
        ordered["FL_DATE"],
        format="%m/%d/%Y %I:%M:%S %p",
        errors="raise",
    ).dt.normalize()
    
    # Sort by _split_date to ensure that the split is chronological
    ordered = ordered.sort_values("_split_date", kind="stable").reset_index(drop=True)

    # Get the unique dates in chronological order
    dates = ordered["_split_date"].drop_duplicates().tolist()

    # Calculate the indices for the splits based on the ratios
    train_date_end = int(len(dates) * train_ratio)
    validation_date_end = train_date_end + int(len(dates) * validation_ratio)

    # Create sets of dates for each partition
    train_dates = set(dates[:train_date_end])
    validation_dates = set(dates[train_date_end:validation_date_end])
    test_dates = set(dates[validation_date_end:])

    # Create the partitions based on the date sets
    train_df = ordered[ordered["_split_date"].isin(train_dates)].copy()
    validation_df = ordered[ordered["_split_date"].isin(validation_dates)].copy()
    test_df = ordered[ordered["_split_date"].isin(test_dates)].copy()

    # Check if any of the partitions are empty
    if not train_dates or not validation_dates or not test_dates:
        raise ValueError("The split ratios leave an empty temporal partition.")

    return (
        train_df.drop(columns="_split_date").reset_index(drop=True),
        validation_df.drop(columns="_split_date").reset_index(drop=True),
        test_df.drop(columns="_split_date").reset_index(drop=True),
    )


if __name__ == "__main__":
    df = load_data()
    train, validation, test = split_dataset(df)
    print(f"train:      {len(train):,} rows ({len(train) / len(df):.1%})")
    print(f"validation: {len(validation):,} rows ({len(validation) / len(df):.1%})")
    print(f"test:       {len(test):,} rows ({len(test) / len(df):.1%})")
    print(
        "date ranges:",
        f"train={train.FL_DATE.iloc[0]}..{train.FL_DATE.iloc[-1]}",
        f"validation={validation.FL_DATE.iloc[0]}..{validation.FL_DATE.iloc[-1]}",
        f"test={test.FL_DATE.iloc[0]}..{test.FL_DATE.iloc[-1]}",
    )