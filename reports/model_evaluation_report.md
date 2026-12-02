# Model Evaluation Report — AttritionAI (Project ID: 104)

- **Run ID:** `20261202T170345Z`
- **Dataset SHA-256:** `A5C31E38BD7FAFC9BC333884EB181B06B41B8E5E488E8F7CCB27199FB3BE7659`
- **Selected Champion (chosen strictly via 5-fold Training CV Average Precision):** `LogisticRegression`
- **Optimized Threshold (from Training OOF):** `0.37`

## 1. Held-Out Test Set Comparison (n = 294, Evaluated Once)

| Model | Threshold | Accuracy | Bal. Acc | Precision | Recall | F1 | Specificity | ROC-AUC | Avg. Precision | Trap. PR-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DummyClassifier | 0.50 | 0.8401 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.5000 | 0.1599 | 0.5799 | 0.1599 |
| LogisticRegression | 0.50 | 0.8673 | 0.6626 | 0.6538 | 0.3617 | 0.4658 | 0.9636 | 0.8011 | 0.5815 | 0.5765 | 0.1012 |
| LogisticRegression (Optimized Threshold) | 0.37 | 0.8639 | 0.7037 | 0.5946 | 0.4681 | 0.5238 | 0.9393 | 0.8011 | 0.5815 | 0.5765 | 0.1012 |
| DecisionTree | 0.50 | 0.6837 | 0.6222 | 0.2604 | 0.5319 | 0.3497 | 0.7126 | 0.6892 | 0.3028 | 0.3182 | 0.1973 |
| RandomForest | 0.50 | 0.8367 | 0.5410 | 0.4545 | 0.1064 | 0.1724 | 0.9757 | 0.7804 | 0.4388 | 0.4317 | 0.1120 |
| GradientBoosting | 0.50 | 0.8503 | 0.5664 | 0.6364 | 0.1489 | 0.2414 | 0.9838 | 0.8049 | 0.4986 | 0.4902 | 0.1069 |
| KNeighbors | 0.50 | 0.8469 | 0.5213 | 1.0000 | 0.0426 | 0.0816 | 1.0000 | 0.6888 | 0.3383 | 0.3326 | 0.1238 |

> **Metric Transparency:** On the held-out test set, `LogisticRegression` achieved Average Precision = `0.5815` compared to training-selected champion `LogisticRegression` (`0.5815`). Per strict anti-leakage policy, the training-CV champion is retained without post-hoc test-set model switching.

## 2. Champion Confusion Matrix Breakdown (`LogisticRegression`)

- **At Default Threshold (0.50):** TP=17, FP=9, TN=238, FN=30 (Recall=0.3617, Precision=0.6538, F1=0.4658)
- **At Optimized Threshold (0.37):** TP=22, FP=15, TN=232, FN=25 (Recall=0.4681, Precision=0.5946, F1=0.5238)

## 3. Preliminary Feature Importance (Top 10 by Train-Val Permutation Importance)

| Original Feature | Mean AP Drop | Std |
|---|---:|---:|
| `TotalWorkingYears` | 0.35352 | 0.02612 |
| `YearsAtCompany` | 0.22544 | 0.02998 |
| `OverTime` | 0.20998 | 0.05002 |
| `YearsInCurrentRole` | 0.18669 | 0.02256 |
| `YearsWithCurrManager` | 0.14225 | 0.02072 |
| `YearsSinceLastPromotion` | 0.09546 | 0.01839 |
| `NumCompaniesWorked` | 0.09111 | 0.01957 |
| `StockOptionLevel` | 0.08189 | 0.02740 |
| `EnvironmentSatisfaction` | 0.06990 | 0.01573 |
| `BusinessTravel` | 0.06649 | 0.02206 |

> **Note on Impurity Importance:** Gini/Friedman impurity importances (saved alongside standardized Logistic Regression coefficients in `reports/feature_importance.csv`) are biased toward high-cardinality or continuous features and reflect training split behavior rather than causal impact.

## 4. Demographic Fairness Audit (Held-Out Test Set, Protected Features Excluded from Inputs)

| Attribute | Group | n | Actual Positives | Recall | FPR | Predicted Positive Rate | Small Sample (<30) |
|---|---|---:|---:|---:|---:|---:|---|
| `Gender` | Female | 116 | 16 | 0.5625 | 0.0600 | 0.1293 | No |
| `Gender` | Male | 178 | 31 | 0.4194 | 0.0612 | 0.1236 | No |
| `MaritalStatus` | Divorced | 64 | 4 | 0.2500 | 0.0333 | 0.0469 | No |
| `MaritalStatus` | Married | 133 | 18 | 0.3889 | 0.0261 | 0.0752 | No |
| `MaritalStatus` | Single | 97 | 25 | 0.5600 | 0.1389 | 0.2474 | No |
| `AgeGroup` | 18-29 | 68 | 17 | 0.4706 | 0.1176 | 0.2059 | No |
| `AgeGroup` | 30-45 | 178 | 21 | 0.5714 | 0.0382 | 0.1011 | No |
| `AgeGroup` | 46+ | 48 | 9 | 0.2222 | 0.0769 | 0.1042 | No |

## 5. Saved Model Evaluation Figures

- `reports/figures/models/01_cv_vs_test_model_comparison.png`
- `reports/figures/models/02_roc_curves.png`
- `reports/figures/models/03_precision_recall_curves.png`
- `reports/figures/models/04_confusion_matrices.png`
- `reports/figures/models/05_calibration_curve_and_prob_dist.png`
- `reports/figures/models/06_threshold_tradeoff.png`
- `reports/figures/models/07_feature_importance_top15.png`