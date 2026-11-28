"""Fold-safe preprocessing pipelines (leakage prevention).

Every transformer is fit ONLY on the training portion of each fold —
enforced by sklearn Pipeline usage in common.cv.run_cv.

Compliance (see docs/decision_log.md):
- Imputer/encoder statistics are computed from fold-train data only.
- Nothing here reads the competition test set at fit time.
"""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def split_num_cat(X):
    """Return (numeric_cols, categorical_cols) of a dataframe."""
    num = X.select_dtypes(include=[np.number]).columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return num, cat


def make_preprocessor(X, scale: bool = False) -> ColumnTransformer:
    """Build a fold-safe preprocessor for a dataframe X.

    - numeric: median imputation (+ optional standard scaling)
    - categorical: most-frequent imputation + one-hot (unknown -> all-zero)
    """
    num, cat = split_num_cat(X)
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    transformers = [("num", Pipeline(num_steps), num)]
    if cat:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat,
            )
        )
    return ColumnTransformer(transformers=transformers)
