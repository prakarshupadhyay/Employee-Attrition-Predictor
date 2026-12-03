# Frontend Implementation Report — AttritionAI Phase 3

- **Brand & Project:** AttritionAI — Employee Attrition Predictor (Project ID: 104)
- **Design System Skill Applied:** `premium-frontend-design` (installed local skill `SKILL.md`)
- **Creative Intensity Level:** Level 1 — Functional (Academic Analytics Dashboard)

## 1. Architecture Summary

- **Application Shell ([app.py](../app.py)):** Uses `st.navigation` + `st.Page` across exactly 6 pages, renders persistent sidebar branding and live dataset/model/threshold status, and injects local CSS tokens ([assets/styles.css](../assets/styles.css)).
- **Shared Helpers ([src/ui_helpers.py](../src/ui_helpers.py)):** Provides mtime-keyed `@st.cache_data` and `@st.cache_resource` loaders, shared Plotly theme, KPI cards, training-partition example profile selectors, and tenure logical validation.
- **SHAP Backend ([src/explainability.py](../src/explainability.py)):** Wraps `shap.LinearExplainer` with full `1,176`-row training background, aggregates one-hot contributions without double-counting, and mathematically asserts log-odds additivity and sigmoid probability reconstruction.

## 2. Six Implemented Pages

1. **Overview ([pages/overview.py](../pages/overview.py)):** KPI strip (dataset counts separated from held-out test metrics), 4 Plotly workforce charts, summary tables, and direct shortcut buttons to `Predict Employee`, `Model Comparison`, and `Dataset & Analysis`.
2. **Dataset & Analysis ([pages/dataset_analysis.py](../pages/dataset_analysis.py)):** 3 tabs covering Dataset Overview, interactive Dataset Explorer with CSV download, and Training-Partition EDA charts with sample sizes and plain-English interpretations.
3. **Model Comparison ([pages/model_comparison.py](../pages/model_comparison.py)):** Held-out test vs. 5-fold CV comparison tables, Dummy baseline framing, grouped bar chart, selectable Confusion Matrix heatmap, frozen ROC curves, Global SHAP chart, plain-English metric guide, and expandable Phase 2 technical appendix.
4. **Predict Employee ([pages/individual_prediction.py](../pages/individual_prediction.py)):** Complete 27-feature form across 4 grouped sections, `Load Low-Risk Example`, `Load High-Risk Example`, `Reset Form`, logical validation, persistent prediction results, probability-vs-threshold bullet chart, and Individual SHAP log-odds breakdown.
5. **Batch Prediction ([pages/batch_prediction.py](../pages/batch_prediction.py)):** Sample & template CSV downloads, CSV upload preview, transparent row-level validation, batch scoring preserving row order, distribution chart, and CSV export.
6. **About Project ([pages/about_project.py](../pages/about_project.py)):** Viva-ready project summary, 7-stage visual workflow diagram, feature exclusion policy, ethical caveats, and limitations.
