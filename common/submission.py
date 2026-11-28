"""Build and validate submission files.

CRITICAL (verified against the actual data):

1. sample_submission.csv is COMMA-separated:  id,task1,task2,task3,task4,task5
   (the Kaggle webpage text mentions pipe `|`, but the real template file
   uses commas — follow the template file).

2. Test rows are identified by ANS00001..ANS25889 in sample_submission,
   while each task's test.csv uses its own player_id column (Pxxxxxx).
   The mapping from a task's test.csv ROW to the submission row is NOT
   given anywhere (ids differ per task and order differs across tasks).
   → Predictions must be kept IN THE SAME ROW ORDER as each task's
   test.csv, then written in that order into the submission template
   positions (sample_submission row i ← task test.csv row i).
   The validate step below checks row counts to catch ordering mistakes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .paths import SAMPLE_SUBMISSION, SUBMISSIONS_DIR, ensure_output_dirs

TARGET_ROWS = 25889  # ANS00001..ANS25889


def load_template() -> pd.DataFrame:
    """Load the official sample_submission.csv template (comma-separated)."""
    df = pd.read_csv(SAMPLE_SUBMISSION)
    expected_cols = ["id", "task1", "task2", "task3", "task4", "task5"]
    assert list(df.columns) == expected_cols, f"unexpected template columns: {df.columns}"
    assert len(df) == TARGET_ROWS, f"template rows = {len(df)} != {TARGET_ROWS}"
    return df


def write_submission(
    task1=None,
    task2=None,
    task3=None,
    task4=None,
    task5=None,
    out_path=None,
    strict: bool = True,
) -> str:
    """Write a submission file from per-task predictions.

    Each argument is an array-like of length 25889 in the row order of the
    corresponding task's test.csv. Pass None for tasks not yet ready
    (template placeholder values are kept) unless strict=True.

    Returns the path written.
    """
    ensure_output_dirs()
    sub = load_template()
    preds = {1: task1, 2: task2, 3: task3, 4: task4, 5: task5}

    for t, p in preds.items():
        col = f"task{t}"
        if p is None:
            if strict:
                raise ValueError(f"task{t} predictions missing (strict=True)")
            continue
        arr = np.asarray(p).ravel()
        if len(arr) != len(sub):
            raise ValueError(
                f"task{t}: got {len(arr)} predictions but template has {len(sub)} rows. "
                "Predictions must align with each task's test.csv row order."
            )
        sub[col] = arr  # aligns by position: test.csv row i -> submission row i

    if out_path is None:
        out_path = SUBMISSIONS_DIR / "submission.csv"
    sub.to_csv(out_path, index=False, sep=",")
    return str(out_path)


def validate_submission(path: str) -> None:
    """Validate a submission file before uploading to Kaggle.

    Checks: columns, row count, ID sequence, no missing values, task4 in
    {0..4}, task2 in {0..3}, task1/task5 binary {0,1}, task3 finite & >= 0.
    """
    df = pd.read_csv(path)
    expected_cols = ["id", "task1", "task2", "task3", "task4", "task5"]
    assert list(df.columns) == expected_cols, f"wrong columns: {list(df.columns)}"
    assert len(df) == TARGET_ROWS, f"wrong row count: {len(df)} (expected {TARGET_ROWS})"

    ids = df["id"].astype(str)
    expected_ids = [f"ANS{i:05d}" for i in range(1, TARGET_ROWS + 1)]
    assert (ids.values == expected_ids).all(), "id column must be ANS00001..ANS25889 in order"

    # all five task columns must be filled (template ships with task4 blanks)
    missing = {c: int(df[c].isna().sum()) for c in expected_cols[1:]}
    total_missing = sum(missing.values())
    if total_missing:
        detail = ", ".join(f"{k}={v}" for k, v in missing.items() if v)
        raise AssertionError(
            f"submission has {total_missing} missing predictions ({detail}). "
            "Fill every row of every task before uploading."
        )

    def _ints(col: str, lo: int, hi: int):
        v = df[col].astype(float).values
        assert np.all(np.isfinite(v)), f"{col} has non-finite values"
        assert np.all(v == np.round(v)), f"{col} must be integers"
        iv = np.round(v).astype(int)
        assert iv.min() >= lo and iv.max() <= hi, f"{col} values must be in [{lo},{hi}]"
        return iv

    _ints("task1", 0, 1)
    _ints("task2", 0, 3)
    _ints("task4", 0, 4)
    _ints("task5", 0, 1)

    t3 = df["task3"].astype(float).values
    assert np.all(np.isfinite(t3)), "task3 has non-finite values"
    assert (t3 >= 0).all(), "task3 (spending THB) must be >= 0"

    print(f"OK: {path}  ({len(df)} rows)")
    print("  task1 (F2)  unique:", sorted(set(_ints('task1',0,1))))
    print("  task2 (F1)  unique:", sorted(set(_ints('task2',0,3))))
    print("  task3 (NMAE) min/mean/max: %.2f / %.2f / %.2f" % (t3.min(), t3.mean(), t3.max()))
    print("  task4 (F1)  unique:", sorted(set(_ints('task4',0,4))))
    print("  task5 (F3)  unique:", sorted(set(_ints('task5',0,1))))
