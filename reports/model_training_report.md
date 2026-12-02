# Model Training Report — AttritionAI (Project ID: 104)

- **Run ID:** `20261202T170345Z`
- **Stratified Split:** Train = `1176` (190 Yes / 986 No, 16.16%), Test = `294` (47 Yes / 247 No, 15.99%)
- **Random Seed:** `42` | **CV:** `5-fold StratifiedKFold (shuffle=True)`

## 1. Feature Inclusion & Exclusion Policy

- **Excluded Non-Predictive Columns:** `['EmployeeNumber', 'EmployeeCount', 'Over18', 'StandardHours']`
- **Excluded Sensitive Demographic Columns:** `['Gender', 'Age', 'MaritalStatus']`
- **Rationale:** EmployeeNumber is a unique row identifier; EmployeeCount, StandardHours, and Over18 are constant across all rows. Gender, Age, and MaritalStatus are excluded from the primary predictive feature set because they are sensitive personal attributes in employment contexts and are reserved for descriptive EDA and fairness evaluation. Excluding them does not by itself guarantee fairness because correlated proxy attributes remain.

## 2. Feature Engineering Experiment (Training CV Only)

- **Decision:** Retained engineered ratio features (mean CV AP delta = +0.0069).

| Model | Original 27-Feature AP | Engineered 31-Feature AP | AP Delta |
|---|---:|---:|---:|
| LogisticRegression | 0.6320 | 0.6486 | +0.0166 |
| RandomForest | 0.5533 | 0.5506 | -0.0027 |

## 3. Baseline & Tuned 5-Fold Cross-Validation Results

| Stage | Model | Accuracy | Bal. Acc | Precision | Recall | F1 | ROC-AUC | Avg. Precision |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline CV (5-Fold) | DummyClassifier | 0.8384 ± 0.0003 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 ± 0.0000 | 0.1616 ± 0.0003 |
| Baseline CV (5-Fold) | LogisticRegression | 0.8852 ± 0.0140 | 0.6978 | 0.7602 | 0.4211 | 0.5410 | 0.8419 ± 0.0178 | 0.6486 ± 0.0391 |
| Baseline CV (5-Fold) | DecisionTree | 0.7908 ± 0.0234 | 0.6097 | 0.3498 | 0.3421 | 0.3433 | 0.6097 ± 0.0439 | 0.2299 ± 0.0354 |
| Baseline CV (5-Fold) | RandomForest | 0.8640 ± 0.0106 | 0.5917 | 0.9085 | 0.1895 | 0.2981 | 0.7961 ± 0.0292 | 0.5506 ± 0.0572 |
| Baseline CV (5-Fold) | GradientBoosting | 0.8682 ± 0.0110 | 0.6516 | 0.6900 | 0.3316 | 0.4402 | 0.8072 ± 0.0168 | 0.5653 ± 0.0538 |
| Baseline CV (5-Fold) | KNeighbors | 0.8495 ± 0.0044 | 0.5533 | 0.7167 | 0.1158 | 0.1985 | 0.6679 ± 0.0313 | 0.3173 ± 0.0323 |
| Tuned CV (5-Fold) | LogisticRegression | 0.8861 ± 0.0112 | 0.6984 | 0.7672 | 0.4211 | 0.5422 | 0.8411 ± 0.0187 | 0.6494 ± 0.0352 |
| Tuned CV (5-Fold) | DecisionTree | 0.6981 ± 0.0212 | 0.6798 | 0.3007 | 0.6526 | 0.4109 | 0.7179 ± 0.0376 | 0.3600 ± 0.0606 |
| Tuned CV (5-Fold) | RandomForest | 0.8606 ± 0.0061 | 0.5812 | 0.8956 | 0.1684 | 0.2732 | 0.7955 ± 0.0310 | 0.5536 ± 0.0483 |
| Tuned CV (5-Fold) | GradientBoosting | 0.8742 ± 0.0099 | 0.6318 | 0.8825 | 0.2737 | 0.4028 | 0.8228 ± 0.0259 | 0.6148 ± 0.0408 |
| Tuned CV (5-Fold) | KNeighbors | 0.8520 ± 0.0076 | 0.5464 | 0.9200 | 0.0947 | 0.1693 | 0.7623 ± 0.0429 | 0.5056 ± 0.0891 |

## 4. Hyperparameter Tuning Summary (Training CV Only)

> **Note:** Tuned CV scores are model-selection estimates, not independent generalization metrics.

| Algorithm | Search Method | Candidates | Baseline CV AP | Tuned CV AP | Delta | Duration (s) | Best Parameters |
|---|---|---:|---:|---:|---:|---:|---|
| LogisticRegression | GridSearchCV | 12 | 0.6486 | 0.6494 | +0.0008 | 0.50 | `{'C': 0.5, 'class_weight': None, 'solver': 'lbfgs'}` |
| DecisionTree | RandomizedSearchCV | 20 | 0.2299 | 0.3600 | +0.1301 | 0.72 | `{'min_samples_split': 20, 'min_samples_leaf': 10, 'max_depth': 4, 'class_weight': 'balanced'}` |
| RandomForest | RandomizedSearchCV | 20 | 0.5506 | 0.5536 | +0.0030 | 11.52 | `{'n_estimators': 300, 'min_samples_leaf': 3, 'max_features': 'sqrt', 'max_depth': 14, 'class_weight': None}` |
| GradientBoosting | RandomizedSearchCV | 20 | 0.5653 | 0.6148 | +0.0495 | 8.09 | `{'subsample': 0.8, 'n_estimators': 250, 'min_samples_leaf': 10, 'max_depth': 2, 'learning_rate': 0.03}` |
| KNeighbors | GridSearchCV | 24 | 0.3173 | 0.5056 | +0.1883 | 0.87 | `{'metric': 'manhattan', 'n_neighbors': 25, 'weights': 'distance'}` |

## 5. Champion Selection, Calibration & Threshold Optimization (`LogisticRegression`)

- **Selected Champion (highest Tuned CV Average Precision):** `LogisticRegression`
- **Calibration Assessment:** Uncalibrated OOF Brier = `0.0905`, Sigmoid OOF Brier = `0.0923` -> **none (raw probabilities)**
- **Default Threshold (0.50) Train OOF:** F1 = `0.5442`, Precision = `0.7692`, Recall = `0.4211`
- **Optimized Threshold (`0.37`) Train OOF:** F1 = `0.6268`, Precision = `0.6832`, Recall = `0.5789`
- **Imbalance Handling:** Include class_weight in hyperparameter tuning search space for LR, DT, and RF alongside training-only OOF threshold optimization; avoid blind SMOTE on one-hot-encoded mixed tabular features.
- **Serialization Round-Trip Verified:** `True`