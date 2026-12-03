"""Page 2 — Dataset Overview, Interactive Explorer & Exploratory Data Analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from src.eda import add_binned_analysis_columns
from src.ui_helpers import (
    PALETTE,
    apply_plotly_theme,
    load_saved_reports,
    render_disclaimer,
    render_kpi_card,
    render_page_header,
    try_load_dataset,
)

KEY_FEATURE_DESCRIPTIONS = [
    ("Attrition", "Target Variable", "Whether the employee left the company (Yes) or stayed (No)."),
    ("OverTime", "Model Input (Categorical)", "Whether the employee works overtime (Yes or No)."),
    ("Department", "Model Input (Categorical)", "Company department: Sales, Research & Development, or Human Resources."),
    ("JobRole", "Model Input (Categorical)", "Employee's job role (9 roles)."),
    ("MonthlyIncome", "Model Input (Numerical)", "Employee's monthly salary."),
    ("TotalWorkingYears", "Model Input (Numerical)", "Total years of work experience across career."),
    ("YearsAtCompany", "Model Input (Numerical)", "Years spent at the current company."),
    ("JobSatisfaction", "Model Input (Ordinal 1–4)", "Job satisfaction score from 1 (Low) to 4 (Very High)."),
    ("WorkLifeBalance", "Model Input (Ordinal 1–4)", "Work-life balance rating from 1 (Bad) to 4 (Best)."),
    ("EmployeeCount / Over18 / StandardHours", "Excluded (Constant)", "Same value for every employee, so removed during preprocessing."),
    ("EmployeeNumber", "Excluded (ID)", "Unique employee ID number, removed so the model does not memorize IDs."),
    ("Age / Gender / MaritalStatus", "Excluded (Sensitive)", "Used only for data exploration and fairness checks, not for predictions."),
]


def _compute_group_rates(df_part: pd.DataFrame, col: str) -> pd.DataFrame:
    tmp = df_part.assign(
        _y=(df_part[config.TARGET_COLUMN] == config.POSITIVE_CLASS).astype(int)
    )
    grouped = (
        tmp.groupby(col, observed=False)["_y"]
        .agg(sample_size="count", attrition_count="sum", rate="mean")
        .reset_index()
    )
    grouped["attrition_rate_pct"] = (grouped["rate"] * 100).round(2)
    grouped["group_label"] = grouped[col].astype(str)
    return grouped


def _plot_group_bar(df_grp: pd.DataFrame, title: str, x_label: str) -> go.Figure:
    fig = go.Figure(
        data=[
            go.Bar(
                x=df_grp["group_label"],
                y=df_grp["attrition_rate_pct"],
                marker_color=PALETTE["indigo"],
                text=[
                    f"{r['attrition_rate_pct']:.1f}% (n={r['sample_size']})"
                    for _, r in df_grp.iterrows()
                ],
                textposition="outside",
                cliponaxis=False,
                textfont={"color": PALETTE["text_primary"], "size": 11},
                customdata=df_grp[["sample_size", "attrition_count"]].to_numpy(),
                hovertemplate=(
                    f"<b>%{{x}}</b><br>Attrition Rate: %{{y:.2f}}%<br>"
                    "Sample Size: %{customdata[0]}<br>Left: %{customdata[1]}<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        title=title,
        xaxis_title=x_label,
        yaxis_title="Attrition Rate (%)",
        yaxis_range=[0, max(df_grp["attrition_rate_pct"].max() * 1.28, 15)],
    )
    return apply_plotly_theme(fig, height=340)


def render_dataset_analysis_page() -> None:
    """Render Dataset Overview, Dataset Explorer, and Training Data EDA."""
    render_page_header(
        kicker="Data Exploration · Pandas & EDA",
        title="Dataset & Analysis",
        subtitle=(
            "Inspect the dataset structure, filter employee records, and view key patterns "
            "observed in the training data."
        ),
    )

    df, meta, val_report, ds_err = try_load_dataset()
    if ds_err or df is None or val_report is None:
        st.error(
            f"Unable to load dataset: {ds_err}\n\n"
            f"Expected file: `{config.RAW_DATASET_PATH}`"
        )
        return

    reports = load_saved_reports()
    split_manifest = reports.get("split_manifest")

    tab_overview, tab_explorer, tab_eda = st.tabs(
        ["Dataset Overview", "Dataset Explorer", "Exploratory Data Analysis"]
    )

    # ------------------------------------------------------------------
    # Tab 1: Dataset Overview
    # ------------------------------------------------------------------
    with tab_overview:
        dims = val_report["dimensions"]
        qual = val_report["data_quality"]
        groups = val_report["schema"]["feature_groups"]

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        with c1:
            render_kpi_card("Rows", f"{dims['total_records']:,}", "Employee records")
        with c2:
            render_kpi_card("Columns", f"{dims['total_columns']}", "34 predictors + 1 target")
        with c3:
            render_kpi_card("Missing Values", f"{qual['total_missing_cells']}", "Across all columns", accent="retained")
        with c4:
            render_kpi_card("Duplicate Rows", f"{qual['duplicate_rows']}", "Exact duplicates", accent="retained")
        with c5:
            render_kpi_card("Numerical", f"{len(groups['numerical_features'])}", "Original columns")
        with c6:
            render_kpi_card("Categorical", f"{len(groups['categorical_features'])}", "Original columns")

        st.markdown(
            '<div class="insight-strip">'
            "<strong>What is <code>Attrition</code>?</strong> It is our target column showing whether an "
            "employee left the company (<code>Yes</code> = 237, 16.12%) or stayed (<code>No</code> = 1,233, 83.88%). "
            "Out of the 34 original predictor columns, <strong>27</strong> are used as model inputs after removing "
            "4 non-informative columns and 3 sensitive personal attributes."
            "</div>",
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-heading">Dataset Preview</div>', unsafe_allow_html=True)
        n_preview = st.slider("Preview rows", min_value=5, max_value=50, value=10, step=5)
        st.dataframe(df.head(n_preview), width="stretch")

        st.markdown(
            '<div class="section-heading">Important Column Descriptions</div>',
            unsafe_allow_html=True,
        )
        desc_df = pd.DataFrame(
            KEY_FEATURE_DESCRIPTIONS, columns=["Column", "Role in Project", "Description"]
        )
        st.dataframe(desc_df, width="stretch", hide_index=True)

        with st.expander("Technical Validation & File Integrity Details"):
            const_names = [c["column"] for c in qual["constant_columns"]]
            st.markdown(
                f"- **File Path:** `{meta.get('relative_path')}`\n"
                f"- **File Size:** `{meta.get('file_size_bytes', 0):,} bytes`\n"
                f"- **SHA-256 Hash:** `{meta.get('sha256')}`\n"
                f"- **Constant Columns Detected:** `{const_names}`\n"
                f"- **Class Imbalance Ratio:** `{val_report['target_distribution']['imbalance_ratio_majority_to_minority']}:1`"
            )

    # ------------------------------------------------------------------
    # Tab 2: Dataset Explorer
    # ------------------------------------------------------------------
    with tab_explorer:
        if st.button("Reset Filters", key="reset_explorer_filters"):
            st.session_state["exp_dept"] = []
            st.session_state["exp_role"] = []
            st.session_state["exp_attr"] = "All"
            st.session_state["exp_ot"] = "All"

        f1, f2, f3, f4 = st.columns(4)
        with f1:
            dept_sel = st.multiselect(
                "Department",
                options=sorted(df["Department"].unique().tolist()),
                key="exp_dept",
            )
        with f2:
            role_sel = st.multiselect(
                "Job Role",
                options=sorted(df["JobRole"].unique().tolist()),
                key="exp_role",
            )
        with f3:
            attr_sel = st.selectbox(
                "Attrition",
                options=["All", "Yes", "No"],
                key="exp_attr",
            )
        with f4:
            ot_sel = st.selectbox(
                "Overtime",
                options=["All", "Yes", "No"],
                key="exp_ot",
            )

        filtered = df.copy()
        if dept_sel:
            filtered = filtered[filtered["Department"].isin(dept_sel)]
        if role_sel:
            filtered = filtered[filtered["JobRole"].isin(role_sel)]
        if attr_sel != "All":
            filtered = filtered[filtered["Attrition"] == attr_sel]
        if ot_sel != "All":
            filtered = filtered[filtered["OverTime"] == ot_sel]

        m1, m2, m3 = st.columns(3)
        with m1:
            render_kpi_card("Matching Records", f"{len(filtered):,}", f"Out of {len(df):,} total")
        with m2:
            yes_match = int((filtered["Attrition"] == "Yes").sum())
            rate_match = round((yes_match / len(filtered)) * 100, 2) if len(filtered) else 0.0
            render_kpi_card("Attrition in Selection", f"{rate_match:.2f}%", f"{yes_match:,} left", accent="attrition")
        with m3:
            csv_bytes = filtered.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Filtered CSV",
                data=csv_bytes,
                file_name="filtered_employee_attrition.csv",
                mime="text/csv",
                width="stretch",
                disabled=filtered.empty,
            )

        if filtered.empty:
            st.info("No records match these filters. Click 'Reset Filters' to clear.")
        else:
            st.dataframe(filtered, width="stretch", height=420)

    # ------------------------------------------------------------------
    # Tab 3: Exploratory Data Analysis (Training Data Only)
    # ------------------------------------------------------------------
    with tab_eda:
        if split_manifest and "train_indices" in split_manifest:
            eda_df = df.loc[split_manifest["train_indices"]].copy()
            eda_scope = f"Training Data, n={len(eda_df):,}"
        else:
            eda_df = df.copy()
            eda_scope = f"Full Dataset, n={len(eda_df):,}"

        st.info(
            f"These charts use the **{eda_scope}** so the test data stays unseen during analysis. "
            "Note: Observed patterns show statistical association, not proof of causation."
        )

        binned = add_binned_analysis_columns(eda_df)

        r1_1, r1_2 = st.columns(2, gap="large")
        with r1_1:
            ot_grp = _compute_group_rates(binned, "OverTime")
            st.plotly_chart(
                _plot_group_bar(ot_grp, f"Attrition by Overtime ({eda_scope})", "Overtime"),
                width="stretch",
            )
            st.caption(
                "Employees who worked overtime had a higher observed attrition rate than employees who did not work overtime."
            )
        with r1_2:
            dept_grp = _compute_group_rates(binned, "Department")
            st.plotly_chart(
                _plot_group_bar(dept_grp, f"Attrition by Department ({eda_scope})", "Department"),
                width="stretch",
            )
            st.caption(
                "Sales and Human Resources had higher attrition rates than Research & Development in this sample."
            )

        r2_1, r2_2 = st.columns(2, gap="large")
        with r2_1:
            js_grp = _compute_group_rates(binned, "JobSatisfaction")
            st.plotly_chart(
                _plot_group_bar(js_grp, f"Attrition by Job Satisfaction ({eda_scope})", "Job Satisfaction (1=Low, 4=Very High)"),
                width="stretch",
            )
            st.caption(
                "Employees with low job satisfaction (1) showed a higher observed attrition rate than those with high satisfaction (4)."
            )
        with r2_2:
            wlb_grp = _compute_group_rates(binned, "WorkLifeBalance")
            st.plotly_chart(
                _plot_group_bar(wlb_grp, f"Attrition by Work-Life Balance ({eda_scope})", "Work-Life Balance (1=Bad, 4=Best)"),
                width="stretch",
            )
            st.caption(
                "Poor work-life balance (level 1, smaller group size) is associated with higher observed attrition."
            )

        r3_1, r3_2 = st.columns(2, gap="large")
        with r3_1:
            inc_grp = _compute_group_rates(binned, "IncomeGroup")
            inc_order = ["<3,000", "3,000-5,999", "6,000-9,999", "10,000+"]
            inc_grp["group_label"] = pd.Categorical(
                inc_grp["group_label"], categories=inc_order, ordered=True
            )
            inc_grp = inc_grp.sort_values("group_label")
            st.plotly_chart(
                _plot_group_bar(inc_grp, f"Attrition by Monthly Income ({eda_scope})", "Monthly Income Group"),
                width="stretch",
            )
            st.caption(
                "Lower monthly income groups (< 3,000) show higher observed attrition than higher income groups."
            )
        with r3_2:
            ten_grp = _compute_group_rates(binned, "TenureGroup")
            ten_order = ["0-1 yrs", "2-4 yrs", "5-9 yrs", "10+ yrs"]
            ten_grp["group_label"] = pd.Categorical(
                ten_grp["group_label"], categories=ten_order, ordered=True
            )
            ten_grp = ten_grp.sort_values("group_label")
            st.plotly_chart(
                _plot_group_bar(ten_grp, f"Attrition by Years at Company ({eda_scope})", "Years at Company"),
                width="stretch",
            )
            st.caption(
                "Employees in their first 0–1 years at the company had much higher attrition than employees with 10+ years."
            )

        st.markdown(
            '<div class="section-heading">Numerical Correlation Heatmap</div>',
            unsafe_allow_html=True,
        )
        corr_df = eda_df.select_dtypes(include=[np.number]).drop(
            columns=["EmployeeCount", "StandardHours", "EmployeeNumber"],
            errors="ignore",
        ).copy()
        corr_df["AttritionBinary"] = (
            eda_df[config.TARGET_COLUMN] == config.POSITIVE_CLASS
        ).astype(int)
        corr_mat = corr_df.corr(numeric_only=True).round(2)

        fig_hm = px.imshow(
            corr_mat,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
            title=f"Numerical Feature Correlations ({eda_scope})",
        )
        apply_plotly_theme(fig_hm, height=580)
        st.plotly_chart(fig_hm, width="stretch")
        st.caption(
            "Related career features (such as JobLevel and MonthlyIncome, or YearsAtCompany and YearsWithCurrManager) "
            "move together. Remember that correlation does not prove causation."
        )

    render_disclaimer()


render_dataset_analysis_page()
