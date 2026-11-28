"""Evaluation metrics for all five tasks (Kaggle competition metrics).

Metrics per Kaggle (Overview tab — all macro-averaged where applicable):

  Task 1 : F2 Score  (Macro)   = beta=2
  Task 2 : F1 Score  (Macro)
  Task 3 : NMAE = 1 / (1 + |y - y_hat| / y)
  Task 4 : F1 Score  (Macro)
  Task 5 : F3 Score  (Macro)   = beta=3

NOTE: Submission columns in sample_submission.csv use a COMMA separator
(verified against the actual file) even though the Kaggle webpage text
mentions pipe — always submit comma-separated CSV.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, fbeta_score, mean_absolute_error


# ----------------------------------------------------------------- classification
def f2_macro(y_true, y_pred) -> float:
    """F2 score, macro-averaged (Task 1)."""
    return fbeta_score(y_true, y_pred, beta=2, average="macro")


def f1_macro(y_true, y_pred) -> float:
    """F1 score, macro-averaged (Task 2 & Task 4)."""
    return f1_score(y_true, y_pred, average="macro")


def f3_macro(y_true, y_pred) -> float:
    """F3 score, macro-averaged (Task 5)."""
    return fbeta_score(y_true, y_pred, beta=3, average="macro")


# ----------------------------------------------------------------- regression
def nmae(y_true, y_pred) -> float:
    """Normalized MAE (Task 3): 1 / (1 + MAE / mean(|y|)).

    Implemented as specified: NMAE = 1 / (1 + mean|y - y_hat| / mean|y|).
    Guards against mean(y) == 0.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = mean_absolute_error(y_true, y_pred)
    denom = np.mean(np.abs(y_true))
    if denom == 0:
        return 1.0 / (1.0 + mae)
    return 1.0 / (1.0 + mae / denom)


# ----------------------------------------------------------------- task registry
METRICS = {
    1: f2_macro,
    2: f1_macro,
    3: nmae,
    4: f1_macro,
    5: f3_macro,
}

METRIC_NAMES = {
    1: "F2 (Macro)",
    2: "F1 (Macro)",
    3: "NMAE",
    4: "F1 (Macro)",
    5: "F3 (Macro)",
}


def score_task(task: int, y_true, y_pred) -> float:
    """Score a single task with its official metric."""
    return float(METRICS[task](y_true, y_pred))


# ----------------------------------------------------------------- weighted score
def weighted_score(scores: dict[int, float], weights: dict[int, float] | None = None) -> float:
    """Combined Kaggle leaderboard score: sum(w_i * S_i) / sum(w_i), range [0, 1].

    Each task metric already lies in [0, 1] (NMAE too), so the weighted score
    is in [0, 1]. Default weights = 1/5 each unless the team chooses otherwise
    (the exact weights are defined under the Kaggle 'Evaluation' tab).
    """
    if weights is None:
        weights = {t: 1.0 for t in scores}
    num = sum(weights[t] * scores[t] for t in scores)
    den = sum(weights[t] for t in scores)
    return num / den
