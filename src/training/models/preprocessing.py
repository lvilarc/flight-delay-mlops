"""Input transformations shared by model families (linear models, tree models).

Built from scikit-learn parts only, so loading a saved model needs no code from this project.
Each model file picks one; a new family of model can add its own here.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    KBinsDiscretizer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

HHMM_COLUMNS = ["CRS_DEP_TIME", "CRS_ARR_TIME"]     # local time written as hhmm, e.g. 1015


def linear_preprocessing(groups: dict[str, list[str]]) -> ColumnTransformer:
    """Inputs for a linear model: one-hot categories and calendar, time-of-day buckets, scaled numbers.

    A linear model can only weigh each input up or down, so a category like ORIGIN or a value like
    MONTH must become one 0/1 column per value. hhmm times become 24 equal-width buckets over the
    day (roughly one per hour). Categories not seen in training are ignored instead of failing.
    """
    hhmm = [col for col in groups["numeric"] if col in HHMM_COLUMNS]
    continuous = [col for col in groups["numeric"] if col not in HHMM_COLUMNS]
    return ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), groups["categorical"] + groups["calendar"]),
        ("time_of_day", KBinsDiscretizer(n_bins=24, encode="onehot", strategy="uniform"), hhmm),
        ("continuous", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), continuous),
    ])


def tree_preprocessing(groups: dict[str, list[str]]) -> ColumnTransformer:
    """Inputs for a tree model: categories as integer codes, everything else unchanged.

    Trees split on thresholds, so numbers and hhmm times can be used as they are. Categories not
    seen in training get the code -1 instead of failing.

    The category columns come first in the output, in the order of groups["categorical"]
    (see tree_categorical_positions). The codes are only labels: a model must be told these
    columns are categories, or it reads ATL=15 < JFK=180 as an order that means nothing.
    """
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
    return ColumnTransformer([("categories", encoder, groups["categorical"])], remainder="passthrough")


def tree_categorical_positions(groups: dict[str, list[str]]) -> list[int]:
    """Column positions of the categories in tree_preprocessing's output (they come first)."""
    return list(range(len(groups["categorical"])))
