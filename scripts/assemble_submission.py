"""Assemble a final submission from multiple sources (Phase F/E tool).

Mix per-task columns from different files (e.g., team ML022's best candidate
as base + our Task 5 probe variant), then validate.

Example:
  python scripts/assemble_submission.py \
      --base path/to/team_round5_candidate.csv \
      --task5 predictions/task5_probe_rate10.csv \
      --task3 submissions/submission.csv \
      --out submissions/final_candidate.csv

Rules:
- every overlay must provide exactly 25,889 rows in ANS00001..ANS25889 order
- the output keeps the base file's id column and structure (comma-separated)
- validate_submission() runs before saving
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.submission import validate_submission, load_template


def load_col(path: str, task: int) -> pd.Series:
    """Load one task's predictions from a CSV (column taskN) or .npy file."""
    p = Path(path)
    if p.suffix == ".npy":
        import numpy as np
        arr = np.load(p)
        assert len(arr) == 25889, f"{p}: {len(arr)} rows != 25889"
        return pd.Series(arr)
    df = pd.read_csv(p)
    col = f"task{task}"
    if col in df.columns:
        s = df[col]
        assert len(s) == 25889, f"{p}: {len(s)} rows != 25889"
        return s.reset_index(drop=True)
    if df.shape[1] == 1:  # single-column file
        return df.iloc[:, 0].reset_index(drop=True)
    raise ValueError(f"{p}: no column '{col}' and not a single-column file")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="base submission CSV (comma-separated)")
    ap.add_argument("--task1", help="overlay file for task1")
    ap.add_argument("--task2", help="overlay file for task2")
    ap.add_argument("--task3", help="overlay file for task3")
    ap.add_argument("--task4", help="overlay file for task4")
    ap.add_argument("--task5", help="overlay file for task5")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base = pd.read_csv(args.base)
    assert list(base.columns) == ["id", "task1", "task2", "task3", "task4", "task5"], \
        f"unexpected base columns: {list(base.columns)}"
    assert len(base) == 25889, f"base rows {len(base)} != 25889"

    for t in range(1, 6):
        src = getattr(args, f"task{t}")
        if src:
            base[f"task{t}"] = load_col(src, t).values
            print(f"overlay task{t} <- {src}")

    validate_submission_path = args.out
    Path(validate_submission_path).parent.mkdir(parents=True, exist_ok=True)
    base.to_csv(validate_submission_path, index=False, sep=",")
    try:
        validate_submission(validate_submission_path)
    except AssertionError as e:
        print("VALIDATION FAILED:", e)
        sys.exit(1)
    print(f"OK -> {validate_submission_path}")


if __name__ == "__main__":
    main()
