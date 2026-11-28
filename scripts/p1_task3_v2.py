"""Phase 2 — Task 3: Within-Row Recovery + Log-Anchored Residual Hurdle-Quantile Ensemble.

Implements docs/plan_5tasks_improvement.md Phase 2 (H3-Phase2):
  1. Benchmarks the exact friend task3.ipynb recipe (5 quantiles [.02,.1,.25,.4,.5]
     on log-residual relative to fold-fitted history anchor) on KFold(5, seed=42) & 342.
  2. Trains our Enhanced 5-Fold Log-Anchored Hurdle-Quantile Ensemble:
     - 8-point quantile grid [.02,.05,.10,.15,.20,.30,.40,.50] on log-residual
     - Positive-spending classifier P(y>0) blending LGBMClassifier + CatBoostClassifier
     - Global CatBoostRegressor(loss_function="MAE") on log-residual blended with
       quantile-mixture inside 3-fold Inner CV + optional segment==3 scale multiplier
  3. Gate G1-T3-v2: Must beat BOTH E052 (0.7860) AND friend's task3.ipynb on 5-fold CV,
     >=4/5 folds, 95% bootstrap CI upper bound of dMAE < 0, and seed=342 dMAE < 0.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor

from common import paths
from common.cv import make_splitter
from common.data import load_task, split_X_y, split_test_X
from common.experiment import log_experiment
from common.metrics import nmae

TASK = 3
N_SPLITS = 5
INNER_SPLITS = 3
SEED_MAIN = 42
SEED_REPEAT = 342
ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = ROOT / "experiments" / "p1_v2_task3_summary.json"
Q_FRIEND = [0.02, 0.1, 0.25, 0.4, 0.5]
Q_ROUNDS_FRIEND = [856, 778, 1400, 1398, 1368]
Q_ENHANCED = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]


def recover(raw: pd.DataFrame) -> pd.DataFrame:
    """Stateless within-row accounting recovery + engineering (from task3.ipynb)."""
    x = raw.copy()
    original_h = x["historical_spending"].copy()
    product = x["avg_transaction_value"] * x["total_transactions"]
    x["history_was_missing"] = original_h.isna().astype(float)
    x["history_from_transactions"] = product
    x["historical_spending"] = original_h.fillna(product.where(x["total_transactions"] > 0))
    x["avg_transaction_value"] = x["avg_transaction_value"].fillna(
        x["historical_spending"] / x["total_transactions"].where(x["total_transactions"] > 0)
    )
    x["discount_rate_used"] = x["discount_rate_used"].fillna(
        x["purchases_on_discount"] / x["total_transactions"].where(x["total_transactions"] > 0)
    )
    x["purchases_on_discount"] = x["purchases_on_discount"].fillna(
        x["discount_rate_used"] * x["total_transactions"]
    )

    for col in (
        "historical_spending", "prev_month_spending", "total_transactions",
        "avg_transaction_value", "account_age_days", "purchase_frequency",
        "total_playtime_hours", "sessions_per_week", "friend_count",
        "social_interactions", "days_since_last_purchase",
    ):
        x[f"log_{col}"] = np.log1p(x[col].clip(lower=0))

    x["spending_history_mean"] = x[["historical_spending", "prev_month_spending"]].mean(axis=1)
    x["monthly_vs_history"] = x["prev_month_spending"] / (x["historical_spending"].clip(lower=0) + 1.0)
    x["history_per_transaction"] = x["historical_spending"] / (x["total_transactions"].clip(lower=0) + 1.0)
    x["monthly_transaction_proxy"] = x["avg_transaction_value"] * x["purchase_frequency"]
    x["lifetime_transaction_proxy"] = x["avg_transaction_value"] * x["total_transactions"]
    x["history_per_month"] = 30.0 * x["historical_spending"] / x["account_age_days"].clip(lower=1.0)
    x["weekly_play_minutes"] = x["avg_session_length"] * x["sessions_per_week"]
    x["purchase_vs_session_frequency"] = x["purchase_frequency"] / (x["sessions_per_week"].clip(lower=0) + 1.0)
    x["streak_vs_account_age"] = x["daily_login_streak"] / (x["account_age_days"].clip(lower=0) + 1.0)
    return x.replace([np.inf, -np.inf], np.nan)


def anchor_values(x_rec: pd.DataFrame, raw: pd.DataFrame, settings: dict | None = None):
    """Fold-safe log-spending anchor per segment."""
    groups = raw["segment"].fillna(-1).astype(int).to_numpy()
    if settings is None:
        settings = {}
        for g in np.unique(groups):
            mask = groups == g
            denom = x_rec["prev_month_spending"][mask].where(x_rec["prev_month_spending"][mask] > 0)
            ratio = float((x_rec["historical_spending"][mask] / denom).median())
            if not np.isfinite(ratio):
                ratio = 1.0
            fallback = float(x_rec["historical_spending"][mask].median())
            if not np.isfinite(fallback):
                fallback = 0.0
            settings[int(g)] = (ratio, fallback)

    anchor = np.zeros(len(x_rec))
    for g, (ratio, fallback) in settings.items():
        mask = groups == g
        cand = (
            x_rec["historical_spending"]
            .fillna(x_rec["prev_month_spending"] * ratio)
            .fillna(fallback)
            .clip(lower=0)
            .to_numpy()
        )
        anchor[mask] = np.log1p(cand[mask])
    return anchor, settings


def interp_qmix(prob: np.ndarray, anchor: np.ndarray, q_preds: list[np.ndarray], q_grid: list[float]) -> np.ndarray:
    q = np.maximum(0.0, 1.0 - 0.5 / np.maximum(prob, 1e-12))
    estimates = np.column_stack(
        [np.zeros(len(prob))] + [np.maximum(0.0, np.expm1(np.minimum(20.0, anchor + qp))) for qp in q_preds]
    )
    estimates = np.maximum.accumulate(estimates, axis=1)
    axis = np.asarray([0.0] + q_grid)
    right = np.clip(np.searchsorted(axis, q, side="right"), 1, len(axis) - 1)
    left = right - 1
    w = (q - axis[left]) / (axis[right] - axis[left])
    pred = (1.0 - w) * estimates[np.arange(len(prob)), left] + w * estimates[np.arange(len(prob)), right]
    return np.where(prob > 0.5, np.maximum(0.0, pred), 0.0)


def fit_predict_friend(Xtr_raw: pd.DataFrame, ytr: np.ndarray, Xva_raw: pd.DataFrame) -> np.ndarray:
    x_tr = recover(Xtr_raw)
    a_tr, settings = anchor_values(x_tr, Xtr_raw)
    x_tr["log_spending_anchor"] = a_tr
    pos = ytr > 0
    clf = LGBMClassifier(
        n_estimators=121, learning_rate=0.04, num_leaves=15, min_child_samples=150,
        reg_lambda=8, verbosity=-1, n_jobs=-1, random_state=342,
    ).fit(x_tr, pos)
    target = np.log1p(ytr[pos]) - a_tr[pos]
    models = []
    for q, rounds in zip(Q_FRIEND, Q_ROUNDS_FRIEND):
        m = LGBMRegressor(
            objective="quantile", alpha=q, n_estimators=rounds, learning_rate=0.035,
            num_leaves=23, min_child_samples=60, reg_lambda=5, verbosity=-1, n_jobs=-1, random_state=342,
        ).fit(x_tr.loc[pos], target)
        models.append(m)

    x_va = recover(Xva_raw)
    a_va, _ = anchor_values(x_va, Xva_raw, settings)
    x_va["log_spending_anchor"] = a_va
    prob = clf.predict_proba(x_va)[:, 1]
    q_preds = [m.predict(x_va) for m in models]
    return interp_qmix(prob, a_va, q_preds, Q_FRIEND)


def fit_predict_enhanced(Xtr_raw: pd.DataFrame, ytr: np.ndarray, Xva_raw: pd.DataFrame, seed: int):
    x_tr = recover(Xtr_raw)
    a_tr, settings = anchor_values(x_tr, Xtr_raw)
    x_tr["log_spending_anchor"] = a_tr
    pos = (ytr > 0).astype(int)

    clf_lgb = LGBMClassifier(
        n_estimators=220, learning_rate=0.04, num_leaves=23, min_child_samples=100,
        reg_lambda=6.0, colsample_bytree=0.85, verbosity=-1, n_jobs=-1, random_state=seed,
    ).fit(x_tr, pos)
    clf_cb = CatBoostClassifier(
        iterations=600, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
        random_seed=seed, verbose=0, allow_writing_files=False, thread_count=-1,
    ).fit(x_tr, pos)

    target = np.log1p(ytr[pos == 1]) - a_tr[pos == 1]
    q_models = []
    for q in Q_ENHANCED:
        m = LGBMRegressor(
            objective="quantile", alpha=q, n_estimators=1200, learning_rate=0.035,
            num_leaves=23, min_child_samples=60, reg_lambda=5.0,
            colsample_bytree=0.85, subsample=0.85, subsample_freq=1,
            verbosity=-1, n_jobs=-1, random_state=seed,
        ).fit(x_tr.loc[pos == 1], target)
        q_models.append(m)

    cb_res = CatBoostRegressor(
        loss_function="MAE", iterations=1000, learning_rate=0.04, depth=7,
        random_seed=seed, verbose=0, allow_writing_files=False, thread_count=-1,
    ).fit(x_tr.loc[pos == 1], target)

    x_va = recover(Xva_raw)
    a_va, _ = anchor_values(x_va, Xva_raw, settings)
    x_va["log_spending_anchor"] = a_va
    p_va = 0.5 * clf_lgb.predict_proba(x_va)[:, 1] + 0.5 * clf_cb.predict_proba(x_va)[:, 1]

    q_preds = [m.predict(x_va) for m in q_models]
    pred_qmix = interp_qmix(p_va, a_va, q_preds, Q_ENHANCED)
    pred_cb = np.where(p_va > 0.5, np.maximum(0.0, np.expm1(np.minimum(20.0, a_va + cb_res.predict(x_va)))), 0.0)
    return pred_qmix, pred_cb


def run_cv_suite(X_raw: pd.DataFrame, y: np.ndarray, seed: int):
    splitter = make_splitter(TASK, y, N_SPLITS, seed)
    splits = list(splitter.split(X_raw))
    oof_fr = np.zeros(len(y))
    oof_enh = np.zeros(len(y))
    fr_folds, enh_folds, chosen = [], [], []
    is_seg3 = (X_raw["segment"].fillna(-1).astype(int).to_numpy() == 3)

    for k, (tr, va) in enumerate(splits, 1):
        Xtr, ytr = X_raw.iloc[tr], y[tr]
        Xva, yva = X_raw.iloc[va], y[va]

        # Friend baseline on same fold
        p_fr = fit_predict_friend(Xtr, ytr, Xva)
        oof_fr[va] = p_fr
        s_fr = float(nmae(yva, p_fr))
        fr_folds.append(s_fr)

        # Inner 3-fold CV for blend weight (qmix vs cb_logres) + seg3 multiplier
        inner = make_splitter(TASK, ytr, INNER_SPLITS, seed)
        in_qm, in_cb = np.zeros(len(ytr)), np.zeros(len(ytr))
        for itr, iva in inner.split(Xtr):
            pq, pc = fit_predict_enhanced(Xtr.iloc[itr], ytr[itr], Xtr.iloc[iva], seed)
            in_qm[iva] = pq
            in_cb[iva] = pc

        in_s3 = is_seg3[tr]
        best_s, best_w, best_m = -1.0, 0.8, 1.0
        for w in [0.5, 0.65, 0.75, 0.85, 1.0]:
            mix = w * in_qm + (1.0 - w) * in_cb
            for m3 in [0.98, 1.0, 1.02, 1.05]:
                cand = mix.copy()
                cand[in_s3] *= m3
                sc = float(nmae(ytr, cand))
                if sc > best_s:
                    best_s, best_w, best_m = sc, w, m3

        pq_va, pc_va = fit_predict_enhanced(Xtr, ytr, Xva, seed)
        pred_va = best_w * pq_va + (1.0 - best_w) * pc_va
        pred_va[is_seg3[va]] *= best_m
        oof_enh[va] = pred_va
        s_enh = float(nmae(yva, pred_va))
        enh_folds.append(s_enh)
        chosen.append({"w_qmix": best_w, "mult_seg3": best_m})
        print(f"  [seed={seed}] fold {k}: friend={s_fr:.4f} | enh={s_enh:.4f} (w={best_w}, m3={best_m})", flush=True)

    return oof_fr, fr_folds, oof_enh, enh_folds, chosen, splits


def main() -> None:
    ap = argparse.ArgumentParser()
    args = ap.parse_args()

    paths.ensure_output_dirs()
    X_raw, y = split_X_y(load_task(TASK, "train"), TASK)
    X_raw = X_raw.reset_index(drop=True)
    y = np.asarray(y, float)

    t0 = time.time()
    fr42, fr_f42, enh42, enh_f42, chosen42, splits42 = run_cv_suite(X_raw, y, SEED_MAIN)
    fr342, _, enh342, _, _, _ = run_cv_suite(X_raw, y, SEED_REPEAT)
    secs = float(time.time() - t0)

    nmae_fr42 = float(nmae(y, fr42))
    nmae_enh42 = float(nmae(y, enh42))
    nmae_fr342 = float(nmae(y, fr342))
    nmae_enh342 = float(nmae(y, enh342))
    wins_fr = sum(1 for a, b in zip(enh_f42, fr_f42) if a >= b)

    diff_fr = np.abs(y - enh42) - np.abs(y - fr42)
    rng = np.random.default_rng(342)
    n = len(y)
    ci_fr = np.percentile([diff_fr[rng.integers(0, n, n)].mean() for _ in range(1000)], [2.5, 97.5])
    d342 = float(np.mean(np.abs(y - enh342)) - np.mean(np.abs(y - fr342)))

    gate_pass = bool(
        nmae_enh42 >= 0.7870
        and nmae_enh42 > nmae_fr42
        and wins_fr >= 4
        and ci_fr[1] < 0
        and d342 < 0
    )

    test_pred_path = None
    if gate_pass:
        Xt_raw = split_test_X(load_task(TASK, "test")).reset_index(drop=True)
        pq_t, pc_t = fit_predict_enhanced(X_raw, y, Xt_raw, SEED_MAIN)
        w_fin = float(np.mean([c["w_qmix"] for c in chosen42]))
        m_fin = float(np.median([c["mult_seg3"] for c in chosen42]))
        pred_t = w_fin * pq_t + (1.0 - w_fin) * pc_t
        is_s3_t = (Xt_raw["segment"].fillna(-1).astype(int).to_numpy() == 3)
        pred_t[is_s3_t] *= m_fin
        pred_t = np.round(np.clip(pred_t, 0.0, None), 2)
        test_pred_path = str(paths.PREDICTIONS_DIR / "task3_p1_v2_pred.npy")
        np.save(test_pred_path, pred_t)

    out = {
        "friend_5fold_seed42": nmae_fr42,
        "friend_5fold_seed342": nmae_fr342,
        "p1_v2_seed42": nmae_enh42,
        "p1_v2_seed342": nmae_enh342,
        "wins_vs_friend": wins_fr,
        "boot_ci95_dmae_vs_friend": [float(ci_fr[0]), float(ci_fr[1])],
        "repeat342_dmae_vs_friend": d342,
        "gate_g1_t3_v2_pass": gate_pass,
        "chosen": chosen42,
        "test_pred_path": test_pred_path,
        "seconds": secs,
    }
    SUMMARY_PATH.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
