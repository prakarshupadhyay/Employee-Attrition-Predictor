# Exploratory Data Analysis (EDA) Report — AttritionAI (Project ID: 104)

- **Generated (UTC):** `2026-12-02T17:01:25.543446+00:00`
- **Dataset SHA-256:** `A5C31E38BD7FAFC9BC333884EB181B06B41B8E5E488E8F7CCB27199FB3BE7659`

> **Methodological Separation:** Full-dataset counts are reported strictly for high-level dataset verification. All univariate, bivariate, correlation, and feature-discovery analyses below are computed exclusively on the **training partition (`n = 1176`, random_state=42)** so that the held-out test partition (`n = 294`) remains completely uninspected for modeling decisions.

## 1. Full Dataset Overview

- **Records:** `1,470` | **Columns:** `35`
- **Missing Cells:** `0` | **Duplicate Rows:** `0`
- **Constant Columns:** `['EmployeeCount', 'Over18', 'StandardHours']`
- **Target (`Attrition`):** `Yes = 237` (`16.12%`), `No = 1233` (`83.88%`), Imbalance Ratio = `5.2:1`

## 2. Training-Split Univariate Summary (Selected Key Features)

| Feature | Mean | Std | Min | Median | Max | Skewness |
|---|---:|---:|---:|---:|---:|---:|
| `Age` | 37.0 | 9.18 | 18.0 | 36.0 | 60.0 | 0.404 |
| `MonthlyIncome` | 6544.02 | 4653.74 | 1009.0 | 5004.5 | 19973.0 | 1.333 |
| `TotalWorkingYears` | 11.36 | 7.8 | 0.0 | 10.0 | 40.0 | 1.104 |
| `YearsAtCompany` | 7.05 | 6.09 | 0.0 | 5.0 | 37.0 | 1.733 |
| `DistanceFromHome` | 9.36 | 8.18 | 1.0 | 7.0 | 29.0 | 0.928 |
| `JobSatisfaction` | 2.72 | 1.11 | 1.0 | 3.0 | 4.0 | -0.326 |
| `EnvironmentSatisfaction` | 2.72 | 1.09 | 1.0 | 3.0 | 4.0 | -0.328 |
| `WorkLifeBalance` | 2.76 | 0.72 | 1.0 | 3.0 | 4.0 | -0.57 |
| `JobLevel` | 2.08 | 1.09 | 1.0 | 2.0 | 5.0 | 0.979 |

## 3. Training-Split Bivariate Attrition Rates (% with Sample Size)

### OverTime
| Group | Sample Size (n) | Attrited | Attrition Rate (%) |
|---|---:|---:|---:|
| Yes | 340 | 97 | 28.53% |
| No | 836 | 93 | 11.12% |

### Department
| Department | Sample Size (n) | Attrited | Attrition Rate (%) |
|---|---:|---:|---:|
| Sales | 364 | 76 | 20.88% |
| Human Resources | 48 | 10 | 20.83% |
| Research & Development | 764 | 104 | 13.61% |

### JobRole
| JobRole | Sample Size (n) | Attrited | Attrition Rate (%) | Small Group (<30) |
|---|---:|---:|---:|---|
| Sales Representative | 60 | 25 | 41.67% | No |
| Laboratory Technician | 215 | 58 | 26.98% | No |
| Human Resources | 41 | 10 | 24.39% | No |
| Sales Executive | 273 | 49 | 17.95% | No |
| Research Scientist | 220 | 29 | 13.18% | No |
| Manufacturing Director | 113 | 7 | 6.19% | No |
| Manager | 83 | 5 | 6.02% | No |
| Healthcare Representative | 108 | 6 | 5.56% | No |
| Research Director | 63 | 1 | 1.59% | No |

### Tenure & Income Bands
| Factor | Group | n | Attrition Rate (%) |
|---|---|---:|---:|
| `TenureGroup` | 0-1 yrs | 166 | 38.55% |
| `TenureGroup` | 2-4 yrs | 284 | 16.90% |
| `TenureGroup` | 5-9 yrs | 429 | 11.66% |
| `TenureGroup` | 10+ yrs | 297 | 9.43% |
| `IncomeGroup` | <3,000 | 307 | 29.32% |
| `IncomeGroup` | 3,000-5,999 | 415 | 12.53% |
| `IncomeGroup` | 6,000-9,999 | 225 | 12.44% |
| `IncomeGroup` | 10,000+ | 229 | 8.73% |
| `AgeGroup` | 18-29 | 258 | 28.68% |
| `AgeGroup` | 30-39 | 497 | 15.09% |
| `AgeGroup` | 50+ | 139 | 10.79% |
| `AgeGroup` | 40-49 | 282 | 9.22% |

## 4. Multivariate Associations & Collinearity (Training Partition)

### Top Categorical Associations with Attrition (Chi-Square & Cramér's V)
| Feature | Chi-Square | p-value | Cramér's V |
|---|---:|---:|---:|
| `JobRole` | 84.943 | 0.0 | 0.2688 |
| `OverTime` | 52.775 | 0.0 | 0.2118 |
| `StockOptionLevel` | 44.207 | 0.0 | 0.1939 |
| `MaritalStatus` | 35.16 | 0.0 | 0.1729 |
| `BusinessTravel` | 21.935 | 1.7e-05 | 0.1366 |
| `WorkLifeBalance` | 16.352 | 0.00096 | 0.1179 |
| `JobSatisfaction` | 13.198 | 0.004228 | 0.1059 |
| `Department` | 10.418 | 0.005467 | 0.0941 |

### High Numerical Pairwise Collinearity (`|r| >= 0.70`)
| Feature A | Feature B | Pearson r |
|---|---|---:|
| `JobLevel` | `MonthlyIncome` | 0.947 |
| `JobLevel` | `TotalWorkingYears` | 0.7852 |
| `YearsAtCompany` | `YearsWithCurrManager` | 0.7764 |
| `MonthlyIncome` | `TotalWorkingYears` | 0.7748 |
| `PercentSalaryHike` | `PerformanceRating` | 0.7739 |
| `YearsAtCompany` | `YearsInCurrentRole` | 0.7473 |
| `YearsInCurrentRole` | `YearsWithCurrManager` | 0.7069 |

## 5. Saved EDA Figures

- `reports/figures/eda/01_target_distribution.png`
- `reports/figures/eda/02_univariate_numerical_distributions.png`
- `reports/figures/eda/03_univariate_ordinal_and_overtime.png`
- `reports/figures/eda/04_bivariate_attrition_rates_workplace.png`
- `reports/figures/eda/05_bivariate_attrition_rates_bands.png`
- `reports/figures/eda/06_retained_vs_attrited_boxplots.png`
- `reports/figures/eda/07_numerical_correlation_heatmap.png`

## 6. Statistical & Causal Limitations

- **Correlation is not causation:** Observed associations (such as higher attrition among employees working overtime) indicate statistical patterns in historical data, not proof that a variable directly causes resignation.
- **Small subgroup caution:** Subgroups with `n < 30` (such as `Human Resources` JobRole in the training split) exhibit wider sampling variance and must not be over-interpreted.
- **Fictional single-company snapshot:** Results reflect the IBM synthetic/benchmark HR dataset (`n = 1,470`) and may not generalize to real organizations.