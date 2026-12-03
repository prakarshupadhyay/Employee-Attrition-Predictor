"""Page 6 — About Project, Academic Methodology & Limitations."""

from __future__ import annotations

import streamlit as st

import config
from src.ui_helpers import (
    render_disclaimer,
    render_page_header,
    try_load_dataset,
    try_load_model_artifacts,
)

WORKFLOW_STAGES = [
    ("1. Dataset", "Load and verify the 1,470-row IBM HR CSV with SHA-256 hashing and schema checks."),
    ("2. Train-Test Split", "Split 80/20 stratified (1,176 train / 294 test) before any modeling step."),
    ("3. Preprocessing", "Impute, scale (LR/KNN), and one-hot encode inside training CV folds only."),
    ("4. Model Training", "Compare Dummy baseline plus 5 classifiers with 5-fold StratifiedKFold CV."),
    ("5. Evaluation", "Evaluate frozen models once on the untouched 294-row held-out test set."),
    ("6. Saved Model", "Persist the complete pipeline, schema, and threshold (0.37) via Joblib."),
    ("7. Prediction", "Score individual or batch CSV inputs with SHAP log-odds explanations."),
]


def render_about_project_page() -> None:
    """Render structured viva-ready project documentation."""
    render_page_header(
        kicker=f"Academic Documentation · Project ID {config.PROJECT_ID}",
        title="About Employee Attrition Predictor (AttritionAI)",
        subtitle=(
            "B.Tech Computer Science (AI/ML) Mini-Project · Academic Year 2026–27 · "
            "Educational Decision-Support Demonstration"
        ),
    )

    _, _, val_report, _ = try_load_dataset()
    artifacts, _ = try_load_model_artifacts()

    st.markdown('<div class="section-heading">Problem Statement & Project Objective</div>', unsafe_allow_html=True)
    st.markdown(
        """
        - **What is Employee Attrition?** Employee attrition refers to employees leaving an organization
          voluntarily or involuntarily, creating recruitment costs, onboarding overhead, and loss of domain knowledge.
        - **Problem Statement:** Given historical employee demographic, job, compensation, workload, and satisfaction
          records, can supervised machine learning estimate whether an employee is likely to leave (`Attrition = Yes`)
          or remain (`Attrition = No`) and explain which features contributed to that estimate?
        - **Project Objective:** Build an end-to-end, leakage-free, explainable machine learning workflow and
          interactive Streamlit application suitable for academic analysis and viva presentation.
        """
    )

    st.markdown('<div class="section-heading">End-to-End Machine Learning Workflow</div>', unsafe_allow_html=True)
    cards_html = ['<div class="workflow-grid">']
    for title, desc in WORKFLOW_STAGES:
        num, name = title.split(". ", 1)
        cards_html.append(
            f'<div class="workflow-step">'
            f'<div class="workflow-num">Stage {num}</div>'
            f'<div class="workflow-title">{name}</div>'
            f'<div class="workflow-desc">{desc}</div>'
            f"</div>"
        )
    cards_html.append("</div>")
    st.markdown("".join(cards_html), unsafe_allow_html=True)
    st.info(
        "**Leakage Prevention Guarantee:** All preprocessing estimators (`SimpleImputer`, `StandardScaler`, "
        "`OneHotEncoder`), feature engineering evaluations, hyperparameter tuning, and threshold optimization "
        "occur strictly on the training partition (`n = 1,176`) and within 5-fold cross-validation."
    )

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown('<div class="section-heading">Dataset & Feature Exclusion Policy</div>', unsafe_allow_html=True)
        total_rows = val_report["dimensions"]["total_records"] if val_report else 1470
        total_cols = val_report["dimensions"]["total_columns"] if val_report else 35
        st.markdown(
            f"""
            - **Dataset:** IBM HR Analytics Employee Attrition & Performance (`{total_rows:,}` rows × `{total_cols}` columns,
              zero missing values, zero duplicates; `16.12%` attrition `Yes`).
            - **Excluded Non-Predictive Columns (4):** `EmployeeNumber` (unique ID), `EmployeeCount`,
              `StandardHours`, and `Over18` (constant across all rows).
            - **Excluded Sensitive Attributes (3):** `Age`, `Gender`, and `MaritalStatus` are excluded from
              prediction inputs and used only for descriptive EDA and post-hoc fairness auditing.
            - **Important Fairness Caveat:** Excluding sensitive attributes does **not** automatically guarantee
              fairness because correlated proxy features (such as tenure, job level, or income) remain in the data.
            """
        )

        st.markdown('<div class="section-heading">Technologies Used</div>', unsafe_allow_html=True)
        st.markdown(
            """
            - **Language & App:** Python, Streamlit, Plotly
            - **Data & Visualization:** Pandas, NumPy, Matplotlib, Seaborn
            - **Machine Learning & XAI:** Scikit-learn, Joblib, SHAP (`LinearExplainer`)
            - **Quality Assurance:** Pytest, Streamlit `AppTest`
            """
        )

    with col2:
        st.markdown('<div class="section-heading">Algorithms, Selection & Explainability</div>', unsafe_allow_html=True)
        if artifacts is not None:
            meta = artifacts.metadata
            opt = meta["held_out_test_metrics"]["at_optimized_threshold"]
            selected_line = (
                f"**Selected Model:** `{meta['selected_algorithm']}` (`C={meta['hyperparameters']['C']}`, "
                f"`solver='{meta['hyperparameters']['solver']}'`), chosen by highest 5-fold CV Average Precision "
                f"(`{meta['cv_metrics']['average_precision_mean']:.4f}`), achieving held-out Test AP `{opt['average_precision']:.4f}`, "
                f"ROC-AUC `{opt['roc_auc']:.4f}`, and F1 `{opt['f1']*100:.2f}%` at threshold `{meta['classification_threshold']:.2f}`."
            )
        else:
            selected_line = "**Selected Model:** Logistic Regression (see `models/model_metadata.json` once trained)."

        st.markdown(
            f"""
            - **Algorithms Compared:** `DummyClassifier` (majority-class baseline), `LogisticRegression`,
              `DecisionTreeClassifier`, `RandomForestClassifier`, `GradientBoostingClassifier`, and `KNeighborsClassifier`.
            - {selected_line}
            - **Explainable AI (SHAP):** Uses `shap.LinearExplainer` with a deterministic training-only background
              to decompose individual predictions into exact log-odds feature contributions.
            """
        )

        st.markdown('<div class="section-heading">Limitations, Ethics & Future Scope</div>', unsafe_allow_html=True)
        st.markdown(
            """
            - **Key Limitations:** Small dataset (`1,470` rows), 5.2:1 class imbalance, imperfect recall (`46.81%` on held-out test),
              potential sampling bias, proxy variables, probability uncertainty, single-organization synthetic snapshot, and
              **correlation does not establish causation**.
            - **Ethical Use:** Designed strictly as an educational decision-support demonstration—not validated for real-world
              hiring, promotion, or termination decisions.
            - **Future Scope:** Multi-organization longitudinal datasets, temporal validation splits, drift monitoring,
              and human-in-the-loop retention feedback studies.
            """
        )

    render_disclaimer()


render_about_project_page()
