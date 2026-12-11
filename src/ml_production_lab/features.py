"""Model inputs, the leakage guard and preprocessing."""

from collections.abc import Iterable

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml_production_lab import schema


class LeakageError(ValueError):
    """An identifier or outcome-derived column was offered as a model input."""


def assert_no_leakage(columns: Iterable[str]) -> None:
    leaked = sorted(set(columns) & schema.FORBIDDEN_FEATURES)
    if leaked:
        raise LeakageError(f"forbidden model inputs: {', '.join(leaked)}")


def select_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Allow-list selection: anything not named in schema.FEATURES is dropped."""
    assert_no_leakage(schema.FEATURES)
    return frame[schema.FEATURES].copy()


def build_preprocessor(scale: bool) -> ColumnTransformer:
    numeric = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric.append(("scale", StandardScaler()))
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "encode",
                OneHotEncoder(
                    categories=[schema.TYPE_CATEGORIES],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("type", categorical, schema.CATEGORICAL_FEATURES),
            ("numeric", Pipeline(numeric), schema.NUMERIC_FEATURES),
        ]
    )
