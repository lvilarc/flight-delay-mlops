from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW = PROJECT_ROOT / "data" / "raw"
FILES = sorted(RAW.glob("ontime_*.csv"))

# Only the columns we need, with compact types (category = small integer codes)
DTYPES = {
    "FL_DATE": "string",
    "YEAR": "int16", "MONTH": "int8", "DAY_OF_MONTH": "int8", "DAY_OF_WEEK": "int8",
    "OP_UNIQUE_CARRIER": "category", "ORIGIN": "category", "DEST": "category",
    "ORIGIN_STATE_ABR": "category", "DEST_STATE_ABR": "category",
    "CRS_DEP_TIME": "int16", "CRS_ARR_TIME": "int16",
    "CRS_ELAPSED_TIME": "float32", "DISTANCE": "float32",
    "ARR_DELAY": "float32", "CANCELLED": "float32", "DIVERTED": "float32",
}
CAT_COLS = [c for c, t in DTYPES.items() if t == "category"]
TARGET_CLASSES = ["on_time", "moderate_delay", "severe_delay"]

def load_month(path: Path) -> pd.DataFrame:
    """Load one month and keep only eligible flights."""
    m = pd.read_csv(path, usecols=list(DTYPES), dtype=DTYPES)
    m = m[(m.CANCELLED == 0) & (m.DIVERTED == 0) & m.ARR_DELAY.notna()]
    return m.drop(columns=["CANCELLED", "DIVERTED"])

def make_target(df):
    """Convert arrival delay minutes into the model's three target classes."""
    return pd.cut(
        df["ARR_DELAY"],
        [-float("inf"), 15, 60, float("inf")],
        right=False,
        labels=TARGET_CLASSES,
    )

def load_data():
    """Load and filter all raw months, returning data ready for training."""
    if not FILES:
        raise FileNotFoundError(
            f"No input files found in {RAW}. "
            "Add files matching 'ontime_*.csv' before running data preparation."
        )

    parts = [load_month(path) for path in FILES]

    for col in CAT_COLS:
        cats = pd.api.types.union_categoricals([part[col] for part in parts]).categories
        for part in parts:
            part[col] = part[col].cat.set_categories(cats)

    df = pd.concat(parts, ignore_index=True)
    df["target"] = make_target(df)
    del parts
    return df