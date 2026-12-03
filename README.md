# AttritionAI — Employee Attrition Intelligence (Project ID: 104)

An academic HR workforce analytics and explainable machine learning decision-support web application built on the IBM HR Analytics Employee Attrition & Performance dataset.

> **Educational Disclaimer:** This application is an educational decision-support demonstration, not a production HR or employment decision system. Model predictions reflect statistical patterns learned from historical data and must not be used as the sole basis for employment decisions.

## Current Project Status (Phases 1, 2 & 3 Complete)

- **Phase 1 (Complete):** Legacy audit, canonical dataset verification, clean repository foundation, and data validation (`src/data_loader.py`, `src/data_validator.py`).
- **Phase 2 (Complete):** Exploratory data analysis (`src/eda.py`), leakage-safe preprocessing & feature engineering (`src/preprocessing.py`, `src/feature_engineering.py`), 5-fold cross-validation & tuning across 6 classifiers (`src/train.py`), calibration & threshold optimization, held-out evaluation & demographic fairness audit (`src/evaluate.py`), and single/batch inference engine (`src/predict.py`).
- **Phase 3 (Complete):** Six-page dark-navy & indigo Streamlit application (`app.py`, `pages/`, `assets/styles.css`, `src/ui_helpers.py`) with `shap.LinearExplainer` global and individual log-odds explanations (`src/explainability.py`), interactive data explorer, example-profile prediction form, batch CSV workflow, and viva presentation guides.

## Application Pages (`streamlit run app.py`)

1. **Overview (`pages/overview.py`):** Executive workforce KPIs, full-dataset attrition distribution, training-partition overtime/department/job-role attrition charts, snapshot tables, and page shortcuts.
2. **Dataset & Analysis (`pages/dataset_analysis.py`):** Dataset quality overview, interactive multi-filter explorer with CSV download, and training-partition EDA charts with sample sizes and plain-English interpretations.
3. **Model Comparison (`pages/model_comparison.py`):** 6-classifier comparison across held-out test (`n = 294`) and 5-fold training CV (`n = 1,176`), Dummy baseline comparison, interactive Confusion Matrix, ROC curves, Global SHAP Top-10 chart, and expandable technical appendix.
4. **Predict Employee (`pages/individual_prediction.py`):** 27-feature structured form, `Load Low-Risk Example` / `Load High-Risk Example` / `Reset Form` controls, logical tenure validation, probability vs. threshold bullet chart, illustrative risk category, and Individual SHAP log-odds breakdown.
5. **Batch Prediction (`pages/batch_prediction.py`):** Sample CSV & input template downloads, CSV upload preview, transparent row-level validation, batch scoring preserving row order, distribution chart, and downloadable prediction CSV.
6. **About Project (`pages/about_project.py`):** Viva-ready project summary, 7-stage ML workflow diagram, feature exclusion policy, ethical considerations, and limitations.

### Verified UI Screenshots (`reports/screenshots/`)

- [01_overview_desktop.png](reports/screenshots/01_overview_desktop.png)
- [02_dataset_analysis_desktop.png](reports/screenshots/02_dataset_analysis_desktop.png)
- [03_model_comparison_desktop.png](reports/screenshots/03_model_comparison_desktop.png)
- [04_predict_employee_results_desktop.png](reports/screenshots/04_predict_employee_results_desktop.png)
- [05_predict_employee_shap_desktop.png](reports/screenshots/05_predict_employee_shap_desktop.png)
- [06_batch_prediction_desktop.png](reports/screenshots/06_batch_prediction_desktop.png)
- [07_about_project_desktop.png](reports/screenshots/07_about_project_desktop.png)

## Dataset Description & Attribution

- **File:** `data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv` (`1,470` employee records × `35` columns; `237` `Yes` [`16.12%`] / `1,233` `No` [`83.88%`]; `0` missing values; `0` duplicate rows; SHA-256 `A5C31E38BD7FAFC9BC333884EB181B06B41B8E5E488E8F7CCB27199FB3BE7659`).
- **Attribution:** IBM HR Analytics Employee Attrition & Performance dataset (public distribution via Kaggle: `https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset`). Verify applicable Kaggle/IBM redistribution terms before making a public mirror.

## Model Evaluation & SHAP Summary (Frozen Run `20261202T170345Z`)

- **Selected Champion (strictly via 5-Fold Training CV Average Precision):** `LogisticRegression` (`C=0.5`, `class_weight=None`, `solver='lbfgs'`)
  - **5-Fold Training CV (`n = 1,176`):** Average Precision `0.6494 ± 0.0352`, ROC-AUC `0.8411 ± 0.0187`, Accuracy `0.8861 ± 0.0112`, F1 `0.5422`
  - **Optimized Threshold (Train OOF Max F1):** `0.37` (vs. default `0.50`)
- **Held-Out Test Set (`n = 294`, `47 Yes / 247 No`, Evaluated Once):**
  - At `0.37`: Accuracy `86.39%`, Balanced Accuracy `70.37%`, Precision `59.46%`, Recall `46.81%`, F1 `52.38%`, Specificity `93.93%`, ROC-AUC `0.8011`, Average Precision `0.5815`, Confusion Matrix `TN=232, FP=15, FN=25, TP=22`.
- **SHAP Explainability (`src/explainability.py`):** Uses `shap.LinearExplainer` with a deterministic `1,176`-row training background. Contributions are expressed in **log-odds (logit) units** and grouped cleanly per feature without double-counting, verified to reconstruct model log-odds and sigmoid probabilities to machine precision (`< 1e-15`).

## Project Architecture

```text
Employee-Attrition-Predictor/
├── app.py                      # Unified st.navigation shell & sidebar status
├── config.py                   # Paths, schema constants, thresholds & theme palette
├── requirements.txt            # Pinned Python dependencies
├── README.md                   # Project documentation
├── .streamlit/config.toml      # Dark-navy & indigo Streamlit theme
├── assets/styles.css           # Design tokens & responsive layout CSS
├── pages/
│   ├── overview.py
│   ├── dataset_analysis.py
│   ├── model_comparison.py
│   ├── individual_prediction.py
│   ├── batch_prediction.py
│   └── about_project.py
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── data_validator.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── explainability.py
│   └── ui_helpers.py
├── data/                       # Canonical raw CSV, split manifest & Week 1 report
├── models/                     # Frozen best_model.joblib, candidates & JSON schemas
├── reports/                    # Audits, evaluation metrics, figures, screenshots & guides
└── tests/                      # Automated unit, integration & Streamlit AppTest suite
```

## Installation & Execution (Windows PowerShell)

```powershell
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Employee-Attrition-Predictor

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Launch Application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Individual & Batch Prediction Usage
- **In UI:** Open **Predict Employee** (click `Load High-Risk Example` or `Load Low-Risk Example` -> `Predict Attrition`) or **Batch Prediction** (click `Download Sample CSV`, upload it, and click `Run Prediction`).
- **In Terminal (CLI Demo):** `.\.venv\Scripts\python.exe -m src.predict --demo`

### Training & Testing Commands

```powershell
# Run full automated test suite
.\.venv\Scripts\python.exe -m pytest -v

# Check dependency consistency
.\.venv\Scripts\python.exe -m pip check

# Re-run ML training pipeline (only when explicitly retraining)
.\.venv\Scripts\python.exe -m src.train
```

## Academic Presentation Guides
- [Simple Project Explanation](reports/simple_project_explanation.md)
- [Three-Presenter Demo Guide](reports/demo_guide.md)
- [SHAP Methodology](reports/shap_methodology.md)
- [Academic ML Methodology](reports/academic_ml_methodology.md)

## Known Limitations
- **Small Synthetic Benchmark Dataset:** `1,470` records from a single fictional organization limit real-world generalizability.
- **Class Imbalance (`16.12%` Positive):** Imperfect recall (`46.81%`) and higher subgroup variance (`n < 30`).
- **Correlation vs. Causation:** Statistical patterns and SHAP values reflect model behavior, not causal proof.
- **Fairness Boundaries:** Excluding `Age`, `Gender`, and `MaritalStatus` from inputs does not eliminate proxy correlations.
