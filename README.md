# AttritionAI — Employee Attrition Prediction (Project ID: 104)

University Machine Learning Mini Project built on the IBM HR Analytics Employee Attrition & Performance dataset.

> **Educational ML Project:** Predictions reflect historical patterns in this dataset and are intended for academic study only, not real-world HR or employment decisions.

## Project Team & Assigned Responsibilities

- **Prakarsh Upadhyay** — Team lead, core ML implementation and integration.
- **Om Pandey** — Dataset research, problem statement and documentation.
- **Sparsh Agrawal** — Preprocessing, feature engineering, EDA and visualizations.
- **Shivam Gupta** — Algorithms, model evaluation, testing and application demonstration.

*(Responsibilities above reflect each team member's assigned presentation and project focus area.)*

## Application Pages (`streamlit run app.py`)

1. **Overview (`pages/overview.py`):** Project introduction, 6 main KPI cards (`1,470` employees, `1,233` stayed, `237` left, `16.12%` attrition rate, `Logistic Regression`, `86.39%` test accuracy), attrition charts, and quick navigation shortcuts.
2. **Dataset & Analysis (`pages/dataset_analysis.py`):** Dataset quality summary, interactive filterable data explorer with CSV export, and training-data EDA charts with plain-English explanations.
3. **Model Comparison (`pages/model_comparison.py`):** Comparison of six classifiers (`Dummy Classifier`, `Logistic Regression`, `Decision Tree`, `Random Forest`, `Gradient Boosting`, `K-Nearest Neighbors`) across 5-fold cross-validation and the 294-employee test set, Confusion Matrix, ROC curves, Global SHAP chart, and expandable technical appendix.
4. **Predict Employee (`pages/individual_prediction.py`):** 27-feature employee form grouped into 4 sections (`Job Information`, `Salary and Compensation`, `Work Experience`, `Workplace Satisfaction`), `Load Low-Risk Example` (`~0.09%`) and `Load High-Risk Example` (`~92.45%`) buttons, `Reset Form`, logical validation, probability visualization, and SHAP feature contribution explanation.
5. **Batch Prediction (`pages/batch_prediction.py`):** Sample CSV (`6` employees) and blank header template downloads, CSV upload & validation, distribution chart, row-order-preserving predictions, and CSV export.
6. **About Project (`pages/about_project.py`):** Plain-English academic explanation, 7-step ML workflow, feature exclusion policy, model limitations (`22` of `47` test leavers caught), and team responsibilities.

### Verified Application Screenshots (`reports/screenshots/`)

- [01_overview_desktop.png](reports/screenshots/01_overview_desktop.png)
- [02_dataset_analysis_desktop.png](reports/screenshots/02_dataset_analysis_desktop.png)
- [03_model_comparison_desktop.png](reports/screenshots/03_model_comparison_desktop.png)
- [04_predict_employee_results_desktop.png](reports/screenshots/04_predict_employee_results_desktop.png)
- [05_predict_employee_shap_desktop.png](reports/screenshots/05_predict_employee_shap_desktop.png)
- [06_batch_prediction_desktop.png](reports/screenshots/06_batch_prediction_desktop.png)
- [07_about_project_desktop.png](reports/screenshots/07_about_project_desktop.png)

## Dataset & Model Summary

- **Dataset:** `data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv` (`1,470` rows × `35` columns; `237` `Yes` / `1,233` `No`; `0` missing; `0` duplicates; SHA-256 `A5C31E38BD7FAFC9BC333884EB181B06B41B8E5E488E8F7CCB27199FB3BE7659`).
- **Attribution:** IBM HR Analytics Employee Attrition & Performance dataset (Kaggle public distribution: `https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset`).
- **Selected Model:** `LogisticRegression(C=0.5, solver='lbfgs', class_weight=None)` selected via 5-fold training cross-validation Average Precision (`0.6494 ± 0.0352`).
- **Test Performance (`n = 294`, threshold `0.37`):** Accuracy `86.39%`, Precision `59.46%`, Recall `46.81%` (`TP=22, FP=15, TN=232, FN=25`), F1-score `52.38%`, ROC-AUC `0.8011`, Average Precision `0.5815`.
- **SHAP Explainability (`src/explainability.py`):** Uses `shap.LinearExplainer` with a `1,176`-row training background; contributions are reported in log-odds units.

## Installation & Launch (Windows PowerShell)

```powershell
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Employee-Attrition-Predictor

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run automated tests (33 tests)
.\.venv\Scripts\python.exe -m pytest -v

# Check dependencies
.\.venv\Scripts\python.exe -m pip check

# Launch the Streamlit app
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Academic Guides
- [Simple Project Explanation](reports/simple_project_explanation.md)
- [Four-Presenter Demo Guide](reports/demo_guide.md)
- [SHAP Methodology](reports/shap_methodology.md)
- [Academic ML Methodology](reports/academic_ml_methodology.md)

## Known Limitations
- Small single-company benchmark dataset (`1,470` rows) limiting real-world generalization.
- Imbalanced target (`16.12%` attrition); the model missed `25` of `47` actual test attrition cases.
- Statistical correlations and SHAP feature contributions do not prove causation.
- Excluding `Age`, `Gender`, and `MaritalStatus` from model inputs does not automatically guarantee fairness due to proxy variables.
