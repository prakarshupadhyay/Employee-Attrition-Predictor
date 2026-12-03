# SHAP Explainability Methodology — AttritionAI (Project ID: 104)

This document explains how **SHAP (SHapley Additive exPlanations)** is implemented in [src/explainability.py](../src/explainability.py) and integrated into the Phase 3 Streamlit interface.

---

## 1. Explainer Selection & Frozen Pipeline Alignment

- **Frozen Estimator:** `LogisticRegression(C=0.5, solver='lbfgs', class_weight=None)` inside the persisted scikit-learn `Pipeline` (`models/best_model.joblib`).
- **SHAP Explainer:** `shap.LinearExplainer` initialized with `shap.maskers.Independent(Xt_train, max_samples=1176)` over the **entire training partition** (`n = 1,176` rows from `data/processed/split_manifest.json`).
- **Why Training-Only Background?** Using exclusively training records preserves strict isolation of the `294`-row held-out test set while computing exact deterministic feature expectations.
- **Transformed Feature Alignment:** The fitted preprocessor maps `27` raw input predictors → `31` features after engineered tenure ratios → `49` columns after `OneHotEncoder(handle_unknown="ignore")`. `LinearExplainer` operates on this exact `49`-column transformed matrix in order.

## 2. Explanation Units: Log-Odds (Logit) Space

For binary Logistic Regression, `LinearExplainer` decomposes the linear **log-odds (logit)** prediction for the positive class (`Attrition = Yes`):

$$\text{logit}(p_i) = \ln\left(\frac{p_i}{1 - p_i}\right) = \phi_0 + \sum_{j=1}^{M} \phi_{i, j}$$

- $\phi_0$ (`base_value_logit`) is the expected training-population log-odds baseline.
- $\phi_{i, j}$ is feature $j$'s additive contribution in **log-odds units** for employee $i$.
- Positive $\phi_{i, j} > 0$ pushes the model output **toward** `Attrition = Yes`.
- Negative $\phi_{i, j} < 0$ pushes the model output **away from** `Attrition = Yes` (toward retention).
- **Important Interpretation Rule:** Log-odds contributions are **not** direct percentage-point probability changes because the sigmoid function $\sigma(z) = \frac{1}{1 + e^{-z}}$ is nonlinear.

## 3. Grouping One-Hot Categories Without Double-Counting

One-hot encoding splits a categorical feature (e.g., `JobRole`) into multiple binary columns (`cat__JobRole_Sales Representative`, `cat__JobRole_Manager`, etc.). For each employee row:

$$\Phi_{i, F} = \sum_{c \in F} \phi_{i, c}$$

Summing the dummy SHAP values belonging to the same original categorical column yields the exact net log-odds contribution of that feature while preserving exact additivity across the `27` original + `4` engineered = `31` grouped features. Engineered features (`TenureToTotalExperienceRatio`, `PromotionStagnationRatio`, `RoleDurationRatio`, `ManagerDurationRatio`) remain explicitly labeled separately so they are never hidden or double-counted.

## 4. Mathematical Verification Checks

Every individual explanation produced by `explain_individual_prediction()` verifies:
1. **Additivity:** $|\phi_0 + \sum_j \phi_{i,j} - \text{decision\_function}(X_i)| < 10^{-6}$ (verified in tests at `~4.44e-16`).
2. **Sigmoid Probability Reconstruction:** $|\sigma(\phi_0 + \sum_j \phi_{i,j}) - \text{predict\_proba}(X_i)_{1}| < 10^{-6}$ (verified in tests at `~1.11e-16`).

## 5. Limitations

- **Correlation vs. Causation:** SHAP explains how the *trained model* used features to produce a prediction; it does not prove that a feature caused an employee to resign.
- **Linearity Assumption:** `LinearExplainer` reflects the additive log-odds structure of Logistic Regression and does not capture unmodeled nonlinear interactions.
- **No Prescriptive Decisions:** Explanations are strictly informational and must not be used for automated hiring, firing, or compensation decisions.
