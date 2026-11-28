"""Central path configuration for the CPE342 Player Intelligence project.

Supports both Kaggle folder conventions:
- 01_binary_classification .. 05_anomaly_detection (cpe342-kaggle-main)
- task1 .. task5 (as shown in CPE342_Project_Instruction.pdf)
Set CPE342_DATA_DIR to point to any custom dataset location.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _resolve_data_dir() -> Path:
    env = os.environ.get("CPE342_DATA_DIR")
    if env:
        return Path(env).expanduser().resolve()
    for cand in (
        ROOT / "data",
        ROOT / "cpe342-kaggle-main",
        ROOT.parent / "project" / "cpe342-kaggle-main",
        ROOT.parent / "cpe342-kaggle-main",
        ROOT.parent / "data",
        ROOT,
    ):
        if (cand / "01_binary_classification").is_dir() or (cand / "task1").is_dir():
            return cand
    return ROOT / "data"


DATA_DIR = _resolve_data_dir()


def _resolve_task_dir(num: int, long_name: str) -> Path:
    for name in (long_name, f"task{num}"):
        p = DATA_DIR / name
        if p.is_dir():
            return p
    return DATA_DIR / long_name


TASK_DIRS = {
    1: _resolve_task_dir(1, "01_binary_classification"),
    2: _resolve_task_dir(2, "02_multiclass_classification"),
    3: _resolve_task_dir(3, "03_regression"),
    4: _resolve_task_dir(4, "04_image_classification"),
    5: _resolve_task_dir(5, "05_anomaly_detection"),
}

SAMPLE_SUBMISSION = DATA_DIR / "sample_submission.csv"

SUBMISSIONS_DIR = ROOT / "submissions"
MODELS_DIR = ROOT / "models"
PREDICTIONS_DIR = ROOT / "predictions"

_T4_NESTED = TASK_DIRS[4] / "task4_image_classification"
_T4_BASE = _T4_NESTED if _T4_NESTED.is_dir() else TASK_DIRS[4]

IMAGE_DIRS = {
    "train": _T4_BASE / "train",
    "test": _T4_BASE / "test",
}
IMAGE_CSV = {
    "train": _T4_BASE / "train.csv",
    "test": _T4_BASE / "test.csv",
}


def ensure_output_dirs() -> None:
    """Create output folders if they do not exist yet."""
    for d in (SUBMISSIONS_DIR, MODELS_DIR, PREDICTIONS_DIR):
        d.mkdir(parents=True, exist_ok=True)
