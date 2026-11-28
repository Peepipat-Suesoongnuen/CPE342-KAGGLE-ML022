# CPE 342 | Machine Learning — Karena Player Intelligence System (Team ML022 — Notebook Edition)

Alternative notebook-centric source code repository for **Team ML022** in the **CPE 342 Player Intelligence System** Kaggle competition (**Final Score: `0.83045`, Rank `#16`** via `cand_t4p8_7m_la10.csv`).

## Team Members (ML022)

| Name | Student ID | Kaggle Account |
| :--- | :---: | :--- |
| นายธนนันท์ ครังตุ้ย (Thananun Krungtui) | `67070507203` | `THANANUN KRUNGTUI` |
| นายภีพิพัฒน์ ซือสูงเนิน (Peepipat Suesoongnuen) | `67070507207` | `Peepipat Suesoongnuen` |
| นายพลัฏฐ์ อมาตย์ชยาภา (Phalat Amachayapha) | `67070507212` | `Phalat Amachayapha` |

---

## Repository Structure

```text
karena-player-intelligence-ml022-ipynb/
├── README.md
├── requirements.txt
├── .gitignore
├── common/                                # Shared data loaders, CV splits, metrics, and validation
├── scripts/                               # Submission assembler and validator
├── Task1/
│   └── task1_cheater_detection.ipynb      # 0.25 CatBoost + 0.75 LightGBM (thr=0.37)
├── Task2/
│   └── task2_player_segmentation.ipynb    # 0.50 NestedSpline + 0.375 CatBoost + 0.125 LightGBM
├── Task3/
│   └── task3_spending_prediction.ipynb    # 3-Family 8-Quantile Hurdle + Soft Seg + Powell
├── Task4/
│   ├── task4_1_grouping.ipynb             # Near-duplicate image grouping (cos >= 0.98)
│   ├── task4_2_train_6models_ood.ipynb    # 6-Model OOD Vision Ensemble + Temperature Scaling
│   ├── task4_3_train_dinov2_large.ipynb   # Group-weighted DINOv2-Large trainer (7th backbone)
│   └── task4_4_logit_adjustment.ipynb     # Train-only Logit Adjustment (tau=1.0, fit_on_test=False)
└── Task5/
    └── task5_anomaly_detection.ipynb      # 6-Profile rules + Missingness Rescue + Kernel-KNN
```

---

## Setup & Reproduction

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
2. **Place competition dataset** under `data/` (or set `CPE342_DATA_DIR`).
3. **Run notebooks in `Task1/` through `Task5/`** in order (Jupyter Lab / VS Code / Google Colab).
4. **Assemble & validate final submission**
   ```bash
   python scripts/assemble_submission.py
   python scripts/validate_submission.py submissions/cand_t4p8_7m_la10.csv
   ```
