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
    ("Attrition", "Target (Yes / No)", "Whether the employee left the organization (Yes) or stayed (No)."),
    ("OverTime", "Categorical (Yes / No)", "Whether the employee works overtime hours."),
    ("Department", "Categorical", "Organizational unit: Sales, R&D, or Human Resources."),
    ("JobRole", "Categorical", "Employee's functional job title (9 distinct roles)."),
    ("MonthlyIncome", "Numerical", "Gross monthly salary in USD."),
    ("TotalWorkingYears", "Numerical", "Total cumulative years of career work experience."),
    ("YearsAtCompany", "Numerical", "Years spent with the current employer."),
    ("JobSatisfaction", "Ordinal (1–4)", "Self-reported job satisfaction from 1 (Low) to 4 (Very High)."),
    ("WorkLifeBalance", "Ordinal (1–4)", "Work-life balance rating from 1 (Bad) to 4 (Best)."),
    ("EmployeeCount / Over18 / StandardHours", "Constant (Excluded)", "Single constant value across all rows; excluded in ML pipelines."),
    ("EmployeeNumber", "Identifier (Excluded)", "Unique employee ID; excluded to avoid memorization."),
    ("Age / Gender / MaritalStatus", "Demographic (Excluded)", "Reserved for EDA and fairness auditing; excluded from prediction inputs."),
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
        yaxis_range=[0, max(df_grp["attrition_rate_pct"].max() * 1.25, 15)],
    )
    return apply_plotly_theme(fig, height=340)


def render_dataset_analysis_page() -> None:
    """Render Dataset Overview, Dataset Explorer, and Training-Split EDA."""
    render_page_header(
        kicker="Data Exploration · Full Snapshot & Training-Split EDA",
        title="Dataset & Exploratory Analysis",
        subtitle=(
            "Inspect dataset quality, filter employee records safely, and explore statistical "
            "attrition patterns without leaking held-out test records into modeling decisions."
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
            render_kpi_card("Columns", f"{dims['total_columns']}", f"{dims['predictor_column_count']} predictors + target")
        with c3:
            render_kpi_card("Missing Cells", f"{qual['total_missing_cells']}", "Across all columns", accent="retained")
        with c4:
            render_kpi_card("Duplicates", f"{qual['duplicate_rows']}", "Exact duplicate rows", accent="retained")
        with c5:
            render_kpi_card("Numerical", f"{len(groups['numerical_features'])}", "Predictor columns")
        with c6:
            render_kpi_card("Categorical", f"{len(groups['categorical_features'])}", "Predictor columns")

        st.markdown(
            '<div class="insight-strip">'
            "<strong>Target Variable (<code>Attrition</code>):</strong> Represents whether an employee left "
            "the company (<code>Yes</code> = 237 records, 16.12%) or remained (<code>No</code> = 1,233 records, 83.88%). "
            "Because the dataset is imbalanced (5.2 : 1), evaluating models solely on accuracy would be misleading."
            "</div>",
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-heading">Dataset Preview</div>', unsafe_allow_html=True)
        n_preview = st.slider("Preview rows", min_value=5, max_value=50, value=10, step=5)
        st.dataframe(df.head(n_preview), width="stretch")

        st.markdown(
            '<div class="section-heading">Important Feature Descriptions</div>',
            unsafe_allow_html=True,
        )
        desc_df = pd.DataFrame(
            KEY_FEATURE_DESCRIPTIONS, columns=["Feature", "Type / Role", "Description"]
        )
        st.dataframe(desc_df, width="stretch", hide_index=True)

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
            render_kpi_card("Matching Attrition", f"{rate_match:.2f}%", f"{yes_match:,} left in selection", accent="attrition")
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
            st.info("No records match the current filter combination. Click 'Reset Filters' to clear.")
        else:
            st.dataframe(filtered, width="stretch", height=420)

    # ------------------------------------------------------------------
    # Tab 3: Exploratory Data Analysis (Training Partition Only)
    # ------------------------------------------------------------------
    with tab_eda:
        if split_manifest and "train_indices" in split_manifest:
            eda_df = df.loc[split_manifest["train_indices"]].copy()
            eda_scope = f"Training Partition, n = {len(eda_df):,}"
        else:
            eda_df = df.copy()
            eda_scope = f"Full Dataset, n = {len(eda_df):,}"

        st.info(
            f"Exploratory charts below are computed on **{eda_scope}** so held-out test records "
            "are never inspected for modeling decisions. Note: Statistical associations do not imply causation."
        )

        binned = add_binned_analysis_columns(eda_df)

        r1_1, r1_2 = st.columns(2, gap="large")
        with r1_1:
            ot_grp = _compute_group_rates(binned, "OverTime")
            st.plotly_chart(
                _plot_group_bar(ot_grp, f"Attrition Rate by Overtime ({eda_scope})", "OverTime"),
                width="stretch",
            )
            st.caption(
                "Employees working overtime show more than double the attrition rate compared to those without overtime in this sample."
            )
        with r1_2:
            dept_grp = _compute_group_rates(binned, "Department")
            st.plotly_chart(
                _plot_group_bar(dept_grp, f"Attrition Rate by Department ({eda_scope})", "Department"),
                width="stretch",
            )
            st.caption(
                "Sales and Human Resources exhibit higher observed attrition percentages than Research & Development."
            )

        r2_1, r2_2 = st.columns(2, gap="large")
        with r2_1:
            js_grp = _compute_group_rates(binned, "JobSatisfaction")
            st.plotly_chart(
                _plot_group_bar(js_grp, f"Attrition Rate by Job Satisfaction ({eda_scope})", "Job Satisfaction (1=Low, 4=Very High)"),
                width="stretch",
            )
            st.caption(
                "Lower job satisfaction scores (level 1) correspond to higher attrition rates than very high satisfaction (level 4)."
            )
        with r2_2:
            wlb_grp = _compute_group_rates(binned, "WorkLifeBalance")
            st.plotly_chart(
                _plot_group_bar(wlb_grp, f"Attrition Rate by Work-Life Balance ({eda_scope})", "Work-Life Balance (1=Bad, 4=Best)"),
                width="stretch",
            )
            st.caption(
                "Employees reporting poor work-life balance (level 1, smaller sample size) have noticeably higher attrition than higher balance tiers."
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
                _plot_group_bar(inc_grp, f"Attrition Rate by Monthly Income Band ({eda_scope})", "Monthly Income (USD)"),
                width="stretch",
            )
            st.caption(
                "Attrition is highest in the lowest compensation tier (< $3,000/month) and decreases steadily in higher pay bands."
            )
        with r3_2:
            ten_grp = _compute_group_rates(binned, "TenureGroup")
            ten_order = ["0-1 yrs", "2-4 yrs", "5-9 yrs", "10+ yrs"]
            ten_grp["group_label"] = pd.Categorical(
                ten_grp["group_label"], categories=ten_order, ordered=True
            )
            ten_grp = ten_grp.sort_values("group_label")
            st.plotly_chart(
                _plot_group_bar(ten_grp, f"Attrition Rate by Company Tenure ({eda_scope})", "Years at Company"),
                width="stretch",
            )
            st.caption(
                "Newer employees (0–1 years at company) exhibit substantially higher turnover than long-tenured employees (10+ years)."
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
            "Strong positive correlations appear among experience and tenure variables (e.g., JobLevel with MonthlyIncome, "
            "and YearsAtCompany with YearsWithCurrManager). Correlation reflects linear association, not causation."
        )

    render_disclaimer()


render_dataset_analysis_page()
