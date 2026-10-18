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

    # Sort by date, then split into train/validation/test
    ordered = df.copy()
    ordered["_split_date"] = pd.to_datetime(
        ordered["FL_DATE"],
        format="%m/%d/%Y %I:%M:%S %p",
        errors="raise",
    )
    
    # Sort the dataset by the temporary _split_date column, using a stable sort to maintain the order of rows with the same date. 
    # Then drop the _split_date column and reset the index of the DataFrame.
    ordered = (
        ordered
        .sort_values("_split_date", kind="stable")
        .drop(columns="_split_date")
        .reset_index(drop=True)
    )

    # Calculate the indices for splitting the dataset based on the specified ratios.
    train_end = int(len(ordered) * train_ratio)
    validation_end = train_end + int(len(ordered) * validation_ratio)

    train_df = ordered.iloc[:train_end].copy()
    validation_df = ordered.iloc[train_end:validation_end].copy()
    test_df = ordered.iloc[validation_end:].copy()

    return train_df, validation_df, test_df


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