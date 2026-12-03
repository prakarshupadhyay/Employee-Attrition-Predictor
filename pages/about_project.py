"""Page 6 — About Project, Academic Overview & Team Responsibilities."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from src.ui_helpers import (
    format_algorithm_name,
    render_disclaimer,
    render_page_header,
    try_load_dataset,
    try_load_model_artifacts,
)

WORKFLOW_STAGES = [
    ("1. Load Dataset", "Load the 1,470-row IBM HR CSV file and check for missing or duplicate values."),
    ("2. Split Data", "Split data 80/20 stratified into 1,176 training and 294 test records."),
    ("3. Preprocess Data", "Scale numbers and encode categories using parameters fitted only on training data."),
    ("4. Train Models", "Train Dummy baseline and 5 classifiers using 5-fold cross-validation."),
    ("5. Evaluate Models", "Evaluate final trained models once on the 294-employee test dataset."),
    ("6. Save Best Model", "Save the Logistic Regression pipeline, input schema, and threshold (0.37)."),
    ("7. Make Predictions", "Predict individual or batch attrition and explain features with SHAP."),
]

TEAM_RESPONSIBILITIES = [
    ("Prakarsh Upadhyay", "Team lead, core ML implementation and integration"),
    ("Om Pandey", "Dataset research, problem statement and documentation"),
    ("Sparsh Agrawal", "Preprocessing, feature engineering, EDA and visualizations"),
    ("Shivam Gupta", "Algorithms, model evaluation, testing and application demonstration"),
]


def render_about_project_page() -> None:
    """Render clear undergraduate-level project documentation."""
    render_page_header(
        kicker=f"University Machine Learning Mini Project — Project ID {config.PROJECT_ID}",
        title="About This Project",
        subtitle="Employee Attrition Predictor (AttritionAI) — Problem Statement, ML Workflow & Limitations",
    )

    _, _, val_report, _ = try_load_dataset()
    artifacts, _ = try_load_model_artifacts()

    st.markdown('<div class="section-heading">What Is Employee Attrition & Problem Statement?</div>', unsafe_allow_html=True)
    st.markdown(
        """
        - **What is Employee Attrition?** Employee attrition means employees leaving an organization
          (voluntarily or otherwise), which increases hiring costs, training time, and loss of team experience.
        - **Problem Statement:** Using historical HR records (job role, salary, tenure, overtime, and satisfaction),
          can a supervised machine learning model estimate whether an employee is likely to leave (`Attrition = Yes`)
          or stay (`Attrition = No`), while showing which factors influenced that prediction?
        - **Project Objective:** Build a clear, reproducible, and explainable machine learning web application
          for an introductory university machine learning mini project.
        """
    )

    st.markdown('<div class="section-heading">Machine Learning Workflow</div>', unsafe_allow_html=True)
    cards_html = ['<div class="workflow-grid">']
    for title, desc in WORKFLOW_STAGES:
        num, name = title.split(". ", 1)
        cards_html.append(
            f'<div class="workflow-step">'
            f'<div class="workflow-num">Step {num}</div>'
            f'<div class="workflow-title">{name}</div>'
            f'<div class="workflow-desc">{desc}</div>'
            f"</div>"
        )
    cards_html.append("</div>")
    st.markdown("".join(cards_html), unsafe_allow_html=True)
    st.info(
        "**Preventing Data Leakage:** Preprocessing steps (missing-value imputation, scaling, and one-hot encoding) "
        "and model tuning are fitted only on the training data (1,176 employees) within cross-validation folds, "
        "keeping the 294-employee test data isolated until final evaluation."
    )

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown('<div class="section-heading">Dataset & Feature Policy</div>', unsafe_allow_html=True)
        total_rows = val_report["dimensions"]["total_records"] if val_report else 1470
        total_cols = val_report["dimensions"]["total_columns"] if val_report else 35
        st.markdown(
            f"""
            - **Dataset:** IBM HR Analytics Employee Attrition & Performance (`{total_rows:,}` records,
              `{total_cols}` columns, `0` missing values, `0` duplicate rows; `16.12%` left, `83.88%` stayed).
            - **Excluded Non-Predictive Columns (4):** `EmployeeNumber` (unique ID) and constant columns
              `EmployeeCount`, `StandardHours`, and `Over18`.
            - **Excluded Sensitive Attributes (3):** `Age`, `Gender`, and `MaritalStatus` were excluded from
              prediction inputs and used only for data exploration and fairness checks.
            - **Fairness Note:** Excluding sensitive columns does **not** automatically guarantee fairness,
              because related variables (like total working years or job level) remain in the dataset.
            """
        )

        st.markdown('<div class="section-heading">Technologies Used</div>', unsafe_allow_html=True)
        st.markdown(
            """
            - **Programming & App:** Python, Streamlit, Plotly
            - **Data Analysis & Plots:** Pandas, NumPy, Matplotlib, Seaborn
            - **Machine Learning & XAI:** Scikit-learn, Joblib, SHAP
            - **Testing:** Pytest
            """
        )

    with col2:
        st.markdown('<div class="section-heading">Algorithms, Best Model & Explainable AI</div>', unsafe_allow_html=True)
        if artifacts is not None:
            meta = artifacts.metadata
            opt = meta["held_out_test_metrics"]["at_optimized_threshold"]
            tp_cnt = opt["tp"]
            pos_total = opt["tp"] + opt["fn"]
            test_total = opt["tp"] + opt["tn"] + opt["fp"] + opt["fn"]
            model_summary = (
                f"**Best Model Selected:** `{format_algorithm_name(str(meta['selected_algorithm']))}` achieved the highest "
                f"5-fold cross-validation Average Precision (`{meta['cv_metrics']['average_precision_mean']:.4f}`). "
                f"On the {test_total}-employee test set (using threshold `{meta['classification_threshold']:.2f}`), it achieved "
                f"`{opt['accuracy']*100:.2f}%` accuracy, `{opt['precision']*100:.2f}%` precision, `{opt['recall']*100:.2f}%` recall "
                f"(identifying **{tp_cnt} of the {pos_total}** actual attrition cases), `{opt['f1']*100:.2f}%` F1-score, "
                f"and `{opt['roc_auc']:.4f}` ROC-AUC."
            )
        else:
            model_summary = "**Best Model Selected:** Logistic Regression (see `models/model_metadata.json`)."

        st.markdown(
            f"""
            - **Algorithms Compared:** Dummy Classifier (baseline), Logistic Regression, Decision Tree,
              Random Forest, Gradient Boosting, and K-Nearest Neighbors (KNN).
            - {model_summary}
            - **Explainable AI (SHAP):** Shows which employee characteristics pushed the prediction higher
              or lower for both the overall model and individual predictions.
            """
        )

        st.markdown('<div class="section-heading">Limitations & Future Scope</div>', unsafe_allow_html=True)
        st.markdown(
            """
            - **Important Limitations:**
              - Small single-company dataset (`1,470` rows) that may not reflect real companies.
              - Imbalanced classes (`16.12%` attrition); the model caught **22 of 47** actual leavers in testing (25 were missed).
              - Correlation is not causation—feature patterns show model associations, not guaranteed reasons why someone leaves.
              - Intended purely as an educational demonstration, not for real hiring or firing decisions.
            - **Future Scope:** Testing on larger multi-company datasets, tracking changes over time, and collecting domain feedback.
            """
        )

    st.markdown('<div class="section-heading">Team & Assigned Responsibilities</div>', unsafe_allow_html=True)
    team_df = pd.DataFrame(
        TEAM_RESPONSIBILITIES,
        columns=["Team Member", "Assigned Presentation Responsibility"],
    )
    st.dataframe(team_df, width="stretch", hide_index=True)
    st.caption(
        "Note: Responsibilities above list each team member's assigned presentation and project focus area."
    )

    render_disclaimer()


render_about_project_page()
