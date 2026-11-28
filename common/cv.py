"""Cross-validation with fold-safe preprocessing and OOF predictions.

Validation design (Stage 3 — see docs/decision_log.md):

- Task 1 (binary, is_cheater):  StratifiedKFold(5, seed=42) on the 90,816
  labeled rows only.  Metric: F2-macro.  Decision threshold tuned ONLY on
  train OOF predictions (never on test).
- Task 2 (4-class, segment):    StratifiedKFold(5, seed=42).  Metric: F1-macro.
- Task 3 (regression):          KFold(5, shuffle, seed=42).  Metric: NMAE.
- Task 4 (images):              StratifiedKFold(5, seed=42) on train images.
                                Metric: F1-macro.  (GPU pipeline separately.)
- Task 5 (unsupervised):        NO CV possible (no labels anywhere).
                                Rule-based scorer, no fitting (decision Q1=B).

Leakage prevention:
- Imputation/encoding/scaling lives inside sklearn Pipeline -> fit on
  fold-train only, by construction.
- Test set is never seen during validation (compliance: TA Ans 1/2).
- Seeds fixed at 42 everywhere.

Usage:
    from common.cv import run_cv
    result = run_cv(task, model_factory, X, y)   # -> dict with OOF + scores
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, KFold

from .metrics import METRICS, METRIC_NAMES

SEED = 42


def make_splitter(task: int, y=None, n_splits: int = 5, seed: int = SEED):
    """Splitter per task. Classification -> stratified; regression -> KFold."""
    if task == 3:
        return KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def run_cv(task: int, model, X, y, n_splits: int = 5, seed: int = SEED,
           predict_proba: bool = False, verbose: bool = True) -> dict:
    """Run CV with fold-safe preprocessing.

    `model` should be an sklearn Pipeline (preprocessor + estimator) or any
    estimator with fit/predict.  It is CLONED per fold.

    Returns dict: oof (predictions or probabilities), fold_scores, mean, std,
    fit_seconds.  Uses the official metric of the task.
    """
    metric = METRICS[task]
    y = np.asarray(y)
    splitter = make_splitter(task, y, n_splits, seed)
    splits = splitter.split(X, y) if task != 3 else splitter.split(X)

    oof = np.zeros((len(y),) if not predict_proba else (len(y), 2))
    fold_scores, times = [], []
    for i, (tr, va) in enumerate(splits, 1):
        m = clone(model)
        t0 = time.time()
        Xtr = X.iloc[tr] if hasattr(X, "iloc") else X[tr]
        m.fit(Xtr, y[tr])
        elapsed = time.time() - t0
        times.append(elapsed)
        Xva = X.iloc[va] if hasattr(X, "iloc") else X[va]
        if predict_proba:
            oof[va] = m.predict_proba(Xva)
            pred = (oof[va, 1] >= 0.5).astype(int)
        else:
            oof[va] = m.predict(Xva)
            pred = oof[va]
        s = metric(y[va], pred)
        fold_scores.append(s)
        if verbose:
            print(f"  fold {i}: {METRIC_NAMES[task]} = {s:.4f}  ({elapsed:.1f}s)")
    fold_scores = np.asarray(fold_scores)
    if verbose:
        print(f"  mean = {fold_scores.mean():.4f} ± {fold_scores.std():.4f}")
    return {
        "oof": oof,
        "fold_scores": fold_scores,
        "mean": float(fold_scores.mean()),
        "std": float(fold_scores.std()),
        "fit_seconds": float(np.sum(times)),
    }
