"""Experiment logging (Stage 9 — reproducibility).

Every meaningful run is appended to experiments/experiment_log.csv with:
exp_id, timestamp, task, model, features, val_strategy, hparams, seed,
fold_scores, mean, std, train_time_s, notes.
"""
from __future__ import annotations

import csv
import datetime as dt
from pathlib import Path

from .paths import ROOT

LOG_PATH = ROOT / "experiments" / "experiment_log.csv"

FIELDS = [
    "exp_id", "timestamp", "task", "model", "features", "val_strategy",
    "hparams", "seed", "fold_scores", "mean", "std", "train_time_s", "notes",
]


def log_experiment(task: int, model: str, features: str, val_strategy: str,
                   hparams: str, seed: int, fold_scores, mean: float,
                   std: float, train_time_s: float, notes: str = "") -> str:
    """Append one experiment row; returns the experiment id."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    n_existing = 0
    if LOG_PATH.exists():
        with open(LOG_PATH, newline="") as f:
            n_existing = sum(1 for _ in csv.reader(f)) - 1
    exp_id = f"E{n_existing + 1:03d}"
    row = {
        "exp_id": exp_id,
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "task": task,
        "model": model,
        "features": features,
        "val_strategy": val_strategy,
        "hparams": hparams,
        "seed": seed,
        "fold_scores": ";".join(f"{s:.4f}" for s in fold_scores),
        "mean": f"{mean:.4f}",
        "std": f"{std:.4f}",
        "train_time_s": f"{train_time_s:.1f}",
        "notes": notes,
    }
    write_header = not LOG_PATH.exists()
    with open(LOG_PATH, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            w.writeheader()
        w.writerow(row)
    return exp_id
