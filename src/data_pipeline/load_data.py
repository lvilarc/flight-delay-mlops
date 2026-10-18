#######################################################
### Dataset preparation for flight delay prediction ###
#######################################################

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW = PROJECT_ROOT / "data" / "raw"
FILES = sorted(RAW.glob("ontime_*.csv"))

# Only the columns we need, with compact types (category = small integer codes)
DTYPES = {
    "YEAR": "int16", "MONTH": "int8", "DAY_OF_MONTH": "int8", "DAY_OF_WEEK": "int8",
    "OP_UNIQUE_CARRIER": "category", "ORIGIN": "category", "DEST": "category",
    "ORIGIN_STATE_ABR": "category", "DEST_STATE_ABR": "category",
    "CRS_DEP_TIME": "int16", "CRS_ARR_TIME": "int16",
    "CRS_ELAPSED_TIME": "float32", "DISTANCE": "float32",
    "ARR_DELAY": "float32", "CANCELLED": "float32", "DIVERTED": "float32",
}
CAT_COLS = [c for c, t in DTYPES.items() if t == "category"]

if not FILES:
    raise FileNotFoundError(
        f"No input files found in {RAW}. Add files matching 'ontime_*.csv' before running data preparation."
    )


# One file at a time, keeping only the flights the assignment allows:
# not cancelled, not diverted, with a recorded arrival delay
def load_month(path):
    m = pd.read_csv(path, usecols=list(DTYPES), dtype=DTYPES)
    m = m[(m.CANCELLED == 0) & (m.DIVERTED == 0) & m.ARR_DELAY.notna()]
    return m.drop(columns=["CANCELLED", "DIVERTED"])

parts = [load_month(f) for f in FILES]

# Each month has its own list of airports: align the lists so concat keeps the category type
for col in CAT_COLS:
    cats = pd.api.types.union_categoricals([p[col] for p in parts]).categories
    for p in parts:
        p[col] = p[col].cat.set_categories(cats)

df = pd.concat(parts, ignore_index=True)
del parts

print(f"{len(FILES)} files, {len(df):,} rows, {df.memory_usage(deep=True).sum() / 1e6:,.0f} MB in memory")
print("\n",df.head())


# Label distribution
import matplotlib.pyplot as plt
import seaborn as sns

CLASSES = ["on_time", "moderate_delay", "severe_delay"]
COLORS = sns.color_palette()[:3]

# 3-class target (df is already filtered while loading)
df["target"] = pd.cut(df.ARR_DELAY, [-float("inf"), 15, 60, float("inf")], right=False, labels=CLASSES)

counts = df["target"].value_counts().reindex(CLASSES)
print("\n",pd.DataFrame({"flights": counts, "%": (counts / counts.sum() * 100).round(2)}))