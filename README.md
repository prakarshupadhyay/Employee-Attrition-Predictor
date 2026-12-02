# AttritionAI — Employee Attrition Intelligence (Project ID: 104)

An academic HR workforce analytics and supervised machine learning decision-support project built on the IBM HR Analytics Employee Attrition & Performance dataset.

> **Educational Disclaimer:** This application is an educational decision-support demonstration, not a production HR or employment decision system. Model predictions reflect statistical patterns learned from historical data and must not be used as the sole basis for employment decisions.

## Current Project Status

- **Phase 1 (Complete):** Legacy audit, canonical dataset verification, clean repository foundation, and minimal Streamlit overview dashboard (`app.py`).
- **Phase 2 (Complete):** Full exploratory data analysis (`src/eda.py`), leakage-safe preprocessing & feature engineering (`src/preprocessing.py`, `src/feature_engineering.py`), multi-model 5-fold cross-validation & tuning (`src/train.py`), calibration & threshold optimization, held-out evaluation & demographic fairness audit (`src/evaluate.py`), and single/batch prediction engine (`src/predict.py`).
- **Phase 3 (Planned — Not Yet Implemented):** Multipage Streamlit dashboard (`pages/`), interactive employee prediction forms, bulk CSV upload UI, and interactive SHAP explainability visualizations.

## Dataset Description & Attribution

- **File:** `data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv` (`1,470` employee records × `35` columns; `237` `Yes` [`16.12%`] / `1,233` `No` [`83.88%`]; `0` missing values; `0` duplicate rows).
- **Attribution:** IBM HR Analytics Employee Attrition & Performance dataset (fictional dataset attributed to IBM Watson Analytics; public distribution via Kaggle at `https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset`).
- **Redistribution Note:** Because this dataset is already tracked in the repository and sourced from a third-party public distribution whose primary IBM license terms are not bundled in the repository, verify applicable Kaggle/IBM redistribution terms before making a public repository mirror.

## Implemented Capabilities (Phases 1 & 2)

- **Data Validation (`src/data_loader.py`, `src/data_validator.py`):** Read-only CSV ingestion, SHA-256 verification, schema/constant/identifier checks, and JSON/Markdown audit reporting.
- **Exploratory Data Analysis (`src/eda.py`):** Separates full-dataset descriptive counts from training-split (`n = 1,176`) univariate, bivariate, correlation, and Cramér's V analyses with 7 charts saved under `reports/figures/eda/`.
- **Leakage-Safe Preprocessing & Feature Engineering (`src/preprocessing.py`, `src/feature_engineering.py`):** Stratified 80/20 split (`random_state=42`), exclusion of constant/identifier columns (`EmployeeNumber`, `EmployeeCount`, `StandardHours`, `Over18`) and sensitive demographic columns (`Gender`, `Age`, `MaritalStatus`) from model inputs, plus training-CV-validated tenure ratios (`27` -> `31` raw/engineered -> `49` encoded features).
- **Training, Tuning, Calibration & Thresholding (`src/train.py`):** 5-fold `StratifiedKFold` CV across 6 classifiers (`DummyClassifier`, `LogisticRegression`, `DecisionTree`, `RandomForest`, `GradientBoosting`, `KNeighbors`), bounded `GridSearchCV`/`RandomizedSearchCV` optimizing `average_precision`, sigmoid calibration check, and training-OOF F1 threshold optimization.
- **Evaluation, Interpretability & Fairness (`src/evaluate.py`):** Single-pass held-out test (`n = 294`) evaluation, 7 diagnostic charts under `reports/figures/models/`, train-val permutation importance (`reports/feature_importance.csv`), and demographic group audit (`reports/fairness_analysis.json`).
- **Prediction Engine (`src/predict.py`):** Single-record and row-order-preserving batch predictions with explicit input validation, saved decision threshold (`0.37`), and illustrative presentation risk bands (`Low < 0.30`, `Moderate 0.30-<0.60`, `High >= 0.60`).
- **Streamlit Foundation (`app.py`):** Dark-navy and indigo workforce overview dashboard with read-only model artifact status (never triggers training on page load).

## Evaluation Results Summary (Run `20261202T170345Z`)

- **Selected Champion (strictly via 5-Fold Training CV Average Precision):** `LogisticRegression` (`C=0.5`, `class_weight=None`, `solver='lbfgs'`)
  - **5-Fold Training CV:** Average Precision `0.6494 ± 0.0352`, ROC-AUC `0.8411 ± 0.0187`, Accuracy `0.8861 ± 0.0112`, F1 `0.5422`
  - **Calibration:** Raw probabilities retained (Train OOF Brier `0.0905` vs. Sigmoid OOF Brier `0.0923`)
  - **Optimized Threshold (Train OOF Max F1):** `0.37` (vs. default `0.50`)
- **Held-Out Test Set (`n = 294`, `47 Yes / 247 No`, Evaluated Once):**
  - At `0.50`: Accuracy `0.8673`, Balanced Accuracy `0.6626`, Precision `0.6538`, Recall `0.3617`, F1 `0.4658`, ROC-AUC `0.8011`, Average Precision `0.5815`, Brier `0.1012`
  - At `0.37`: Accuracy `0.8639`, Balanced Accuracy `0.7037`, Precision `0.5946`, Recall `0.4681`, F1 `0.5238`, Specificity `0.9393`, ROC-AUC `0.8011`, Average Precision `0.5815`, Brier `0.1012`

For viva-ready academic explanations of every concept, see [reports/academic_ml_methodology.md](reports/academic_ml_methodology.md).

## Installation & Execution

### Prerequisites
- **Python:** `3.11+` recommended (verified in this workspace on **Python `3.13.14`**).

### Setup (Windows PowerShell)

```powershell
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Employee-Attrition-Predictor

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(On macOS/Linux, activate with `source .venv/bin/activate` and run `python -m ...`.)*

### Commands

```powershell
# 1. Run automated test suite (26 tests)
.\.venv\Scripts\python.exe -m pytest -v

# 2. Run Exploratory Data Analysis
.\.venv\Scripts\python.exe -m src.eda

# 3. Run full ML training, tuning, calibration, and held-out evaluation
.\.venv\Scripts\python.exe -m src.train

# 4. Run single & batch prediction demonstration on held-out records
.\.venv\Scripts\python.exe -m src.predict --demo

# 5. Launch the Phase 1/2 Streamlit foundation dashboard
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Known Limitations

- **Small Synthetic Benchmark Dataset:** `1,470` records from a single fictional organization limit real-world generalizability.
- **Class Imbalance (16.12% Positive):** Minority-class precision/recall metrics carry higher variance across smaller subgroups.
- **Correlation vs. Causation:** Statistical associations and feature importances do not imply causal drivers of employee attrition.
- **Fairness Boundaries:** Excluding `Gender`, `Age`, and `MaritalStatus` from model inputs does not eliminate proxy correlations (such as tenure or compensation); any demographic comparison requires careful human review.
