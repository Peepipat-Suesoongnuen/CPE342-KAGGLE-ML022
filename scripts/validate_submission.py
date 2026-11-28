"""Validate a submission CSV before uploading to Kaggle.

Run:  python scripts/validate_submission.py submissions/submission.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.submission import validate_submission


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: python scripts/validate_submission.py <path/to/submission.csv>")
        sys.exit(1)
    path = sys.argv[1]
    validate_submission(path)


if __name__ == "__main__":
    main()
