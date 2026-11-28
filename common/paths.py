"""Central path configuration for the CPE342 Player Intelligence project.

Data comes from the Kaggle download (cpe342-kaggle-main) — folders are
named 01..05 (not task1..task5 as shown on the competition webpage).
"""
from pathlib import Path

# Repo root (project/)
ROOT = Path(__file__).resolve().parents[1]

# Kaggle-downloaded data
DATA_DIR = ROOT / "cpe342-kaggle-main"

TASK_DIRS = {
    1: DATA_DIR / "01_binary_classification",
    2: DATA_DIR / "02_multiclass_classification",
    3: DATA_DIR / "03_regression",
    4: DATA_DIR / "04_image_classification",
    5: DATA_DIR / "05_anomaly_detection",
}

SAMPLE_SUBMISSION = DATA_DIR / "sample_submission.csv"

# Local outputs
SUBMISSIONS_DIR = ROOT / "submissions"
MODELS_DIR = ROOT / "models"
PREDICTIONS_DIR = ROOT / "predictions"

# Task 4 images (NOT on Kaggle — downloaded from Google Drive per
# 04_image_classification/README.md, unzip keeps a nested folder).
# train.csv/test.csv map images via the `file_name` column.
IMAGE_DIRS = {
    "train": TASK_DIRS[4] / "task4_image_classification" / "train",
    "test": TASK_DIRS[4] / "task4_image_classification" / "test",
}
IMAGE_CSV = {
    "train": TASK_DIRS[4] / "task4_image_classification" / "train.csv",
    "test": TASK_DIRS[4] / "task4_image_classification" / "test.csv",
}


def ensure_output_dirs() -> None:
    """Create output folders if they do not exist yet."""
    for d in (SUBMISSIONS_DIR, MODELS_DIR, PREDICTIONS_DIR):
        d.mkdir(parents=True, exist_ok=True)
