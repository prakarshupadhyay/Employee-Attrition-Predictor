# Dataset Validation Report — AttritionAI (Project ID: 104)

- **Generated (UTC):** `2026-12-02T16:51:12.483427+00:00`
- **Validation Status:** `PASSED`

## 1. Observed File Metadata

- **Filename:** `WA_Fn-UseC_-HR-Employee-Attrition.csv`
- **Relative Path:** `data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv`
- **File Size:** `227977 bytes`
- **SHA-256 Hash:** `A5C31E38BD7FAFC9BC333884EB181B06B41B8E5E488E8F7CCB27199FB3BE7659`

## 2. Observed Dimensions & Quality Summary

| Metric | Observed Value |
|---|---|
| Total Employee Records | 1,470 |
| Total Columns | 35 |
| Predictor Feature Count | 34 |
| Target Column | `Attrition` |
| Total Missing Cells | 0 |
| Exact Duplicate Rows | 0 |
| Constant Columns | `EmployeeCount` (= `1`), `Over18` (= `Y`), `StandardHours` (= `80`) |

## 3. Observed Target Distribution (`Attrition`)

| Class | Count | Percentage |
|---|---:|---:|
| `Yes` (Employee Left) | 237 | 16.12% |
| `No` (Employee Retained) | 1,233 | 83.88% |

- **Class Imbalance Ratio (Majority : Minority):** `5.2 : 1`

## 4. Feature Classification (Observed Predictor Columns)

- **Numerical Features (26):** `Age`, `DailyRate`, `DistanceFromHome`, `Education`, `EmployeeCount`, `EmployeeNumber`, `EnvironmentSatisfaction`, `HourlyRate`, `JobInvolvement`, `JobLevel`, `JobSatisfaction`, `MonthlyIncome`, `MonthlyRate`, `NumCompaniesWorked`, `PercentSalaryHike`, `PerformanceRating`, `RelationshipSatisfaction`, `StandardHours`, `StockOptionLevel`, `TotalWorkingYears`, `TrainingTimesLastYear`, `WorkLifeBalance`, `YearsAtCompany`, `YearsInCurrentRole`, `YearsSinceLastPromotion`, `YearsWithCurrManager`
- **Categorical Features (8):** `BusinessTravel`, `Department`, `EducationField`, `Gender`, `JobRole`, `MaritalStatus`, `Over18`, `OverTime`
- **Binary Predictor Features (3):** `Gender`, `OverTime`, `PerformanceRating`
- **Documented Ordinal Features (9):** `Education`, `EnvironmentSatisfaction`, `JobInvolvement`, `JobLevel`, `JobSatisfaction`, `PerformanceRating`, `RelationshipSatisfaction`, `StockOptionLevel`, `WorkLifeBalance`

## 5. Key Column Inspection

| Column | Dtype | Missing | Unique | Summary |
|---|---|---:|---:|---|
| `EmployeeNumber` | `int64` | 0 | 1470 | min=1, max=2068, mean=1024.87 |
| `EmployeeCount` | `int64` | 0 | 1 | min=1, max=1, mean=1.0 |
| `StandardHours` | `int64` | 0 | 1 | min=80, max=80, mean=80.0 |
| `Over18` | `str` | 0 | 1 | Y: 1470 |
| `Age` | `int64` | 0 | 43 | min=18, max=60, mean=36.92 |
| `MonthlyIncome` | `int64` | 0 | 1349 | min=1009, max=19999, mean=6502.93 |
| `OverTime` | `str` | 0 | 2 | No: 1054, Yes: 416 |
| `JobSatisfaction` | `int64` | 0 | 4 | min=1, max=4, mean=2.73 |
| `Department` | `str` | 0 | 3 | Research & Development: 961, Sales: 446, Human Resources: 63 |
| `JobRole` | `str` | 0 | 9 | Sales Executive: 326, Research Scientist: 292, Laboratory Technician: 259, Manufacturing Director: 145, Healthcare Representative: 131 |
| `YearsAtCompany` | `int64` | 0 | 37 | min=0, max=40, mean=7.01 |
| `Attrition` | `str` | 0 | 2 | No: 1233, Yes: 237 |

## 6. Comparison Against Expected Reference Values

- **Expected Dimensions:** 1470 rows x 35 columns
- **Expected Target Counts:** `Yes` = 237, `No` = 1233
- **Matches Reference Exactly:** `True`
- **Deviations:** None

## 7. Recommendations for Phase 2 Preprocessing

- **Remove Constant Columns (in pipeline only):** `['EmployeeCount', 'Over18', 'StandardHours']`
- **Remove Identifier Columns (in pipeline only):** `['EmployeeNumber']`
- **Encode Categorical Features:** `['BusinessTravel', 'Department', 'EducationField', 'Gender', 'JobRole', 'MaritalStatus', 'Over18', 'OverTime']`
- **Leakage Guardrail:** Apply all column drops, encoding, and scaling inside a scikit-learn Pipeline/ColumnTransformer fitted only on training folds after a stratified train-test split.
