"""Shared data loading & preprocessing helpers for tabular tasks (1, 2, 3, 5)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .paths import TASK_DIRS

ID_COL = "player_id"

TASK_TARGETS = {
    1: "is_cheater",
    2: "segment",
    3: "spending_30d",
    4: "label",           # actual column name (datacard says 'class', PDF says 'game_title')
    5: "is_anomaly",     # test.csv has NO label column (unsupervised)
}


def load_task(task: int, split: str = "train") -> pd.DataFrame:
    """Load train/test CSV for a task. Task 5 has no train split."""
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")
    if task == 5 and split == "train":
        raise FileNotFoundError(
            "Task 5 is unsupervised: no train.csv (see datacard / Kaggle rules)."
        )
    if task == 4:
        # Task 4 CSVs live in the nested image folder (Google Drive download)
        from .paths import IMAGE_CSV
        path = IMAGE_CSV[split]
        if not path.exists():
            raise FileNotFoundError(path)
        return pd.read_csv(path)
    path = TASK_DIRS[task] / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def split_X_y(df: pd.DataFrame, task: int):
    """Return (X, y) for a training dataframe of the given task."""
    target = TASK_TARGETS[task]
    if target not in df.columns:
        raise KeyError(f"target '{target}' not found; columns: {list(df.columns)[:5]}...")
    y = df[target].copy()
    X = df.drop(columns=[target])
    if ID_COL in X.columns:
        X = X.set_index(ID_COL)
    return X, y


def split_test_X(df: pd.DataFrame) -> pd.DataFrame:
    """Return feature matrix (index=player_id) for a test dataframe."""
    X = df.copy()
    if ID_COL in X.columns:
        X = X.set_index(ID_COL)
    return X


def numeric_categorical(X: pd.DataFrame):
    """Split a dataframe into (numeric_cols, categorical_cols)."""
    num = X.select_dtypes(include=[np.number]).columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return num, cat


def basic_preprocess(X: pd.DataFrame, fit: bool = True, state: dict | None = None):
    """Simple preprocessing: median-impute numeric, mode-impute categorical,
    one-hot encode categoricals. Fit with fit=True (returns X, state), or
    transform with fit=False and the previously returned state (returns X).

    This is a placeholder baseline — each task may replace it with its own
    pipeline (encoders, scaling, target transforms, etc.).
    """
    num, cat = numeric_categorical(X)
    X = X.copy()
    if fit:
        state = {"num_median": X[num].median(), "cat_mode": X[cat].mode().iloc[0]}
    st = state
    X[num] = X[num].fillna(st["num_median"])
    X[cat] = X[cat].fillna(st["cat_mode"])
    X = pd.get_dummies(X, columns=cat, dummy_na=False)
    # align columns across fit/transform
    if not fit:
        raise NotImplementedError("transform path: reindex to fit columns in task scripts")
    return X, st
