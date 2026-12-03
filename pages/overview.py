"""Page 1 — Project Overview."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from src.ui_helpers import (
    PALETTE,
    apply_plotly_theme,
    format_algorithm_name,
    load_saved_reports,
    render_disclaimer,
    render_kpi_card,
    render_page_header,
    try_load_dataset,
    try_load_model_artifacts,
)


def _chart_attrition_distribution(yes_count: int, no_count: int) -> go.Figure:
    total = yes_count + no_count
    labels = ["Stayed (No)", "Left (Yes)"]
    counts = [no_count, yes_count]
    pcts = [round((c / total) * 100, 2) if total else 0.0 for c in counts]
    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=counts,
                marker_color=[PALETTE["retained"], PALETTE["attrition"]],
                text=[f"{c:,} ({p:.2f}%)" for c, p in zip(counts, pcts)],
                textposition="outside",
                cliponaxis=False,
                textfont={"color": PALETTE["text_primary"]},
                width=0.45,
                hovertemplate="%{x}<br>Employees: %{y:,}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title="Employees Who Stayed vs. Left (Full Dataset, n=1,470)",
        yaxis_title="Employee Count",
        yaxis_range=[0, max(counts) * 1.20 if counts else 10],
    )
    return apply_plotly_theme(fig, height=340)


def _chart_rate_bars(
    rows: list[dict],
    title: str,
    horizontal: bool = False,
    height: int = 340,
) -> go.Figure:
    df_grp = pd.DataFrame(rows)
    if horizontal:
        df_grp = df_grp.sort_values("attrition_rate_pct", ascending=True)
        fig = go.Figure(
            data=[
                go.Bar(
                    x=df_grp["attrition_rate_pct"],
                    y=df_grp["group"],
                    orientation="h",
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
                        "<b>%{y}</b><br>Attrition Rate: %{x:.2f}%<br>"
                        "Sample Size: %{customdata[0]}<br>"
                        "Left: %{customdata[1]}<extra></extra>"
                    ),
                )
            ]
        )
        fig.update_layout(
            title=title,
            xaxis_title="Attrition Rate (%)",
            xaxis_range=[0, max(df_grp["attrition_rate_pct"].max() * 1.52, 18)],
        )
    else:
        fig = go.Figure(
            data=[
                go.Bar(
                    x=df_grp["group"],
                    y=df_grp["attrition_rate_pct"],
                    marker_color=[
                        PALETTE["attrition"] if g == "Yes" else PALETTE["retained"]
                        for g in df_grp["group"]
                    ]
                    if set(df_grp["group"]) == {"Yes", "No"}
                    else PALETTE["indigo"],
                    text=[
                        f"{r['attrition_rate_pct']:.1f}% (n={r['sample_size']})"
                        for _, r in df_grp.iterrows()
                    ],
                    textposition="outside",
                    cliponaxis=False,
                    textfont={"color": PALETTE["text_primary"], "size": 11},
                    customdata=df_grp[["sample_size", "attrition_count"]].to_numpy(),
                    hovertemplate=(
                        "<b>%{x}</b><br>Attrition Rate: %{y:.2f}%<br>"
                        "Sample Size: %{customdata[0]}<br>"
                        "Left: %{customdata[1]}<extra></extra>"
                    ),
                )
            ]
        )
        fig.update_layout(
            title=title,
            yaxis_title="Attrition Rate (%)",
            yaxis_range=[0, max(df_grp["attrition_rate_pct"].max() * 1.28, 15)],
        )
    return apply_plotly_theme(fig, height=height)


def render_overview_page() -> None:
    """Render the simplified Project Overview dashboard."""
    render_page_header(
        kicker=f"Project ID {config.PROJECT_ID} · Project Overview",
        title="Employee Attrition Prediction",
        subtitle=(
            "This project uses machine learning to predict whether an employee is likely "
            "to leave a company. It also helps us understand patterns in employee attrition."
        ),
    )

    df, meta, val_report, ds_err = try_load_dataset()
    if ds_err or df is None or val_report is None:
        st.error(
            f"Unable to load the employee attrition dataset: {ds_err}\n\n"
            f"Place the CSV file at `{config.RAW_DATASET_PATH}` and reload."
        )
        return

    artifacts, model_err = try_load_model_artifacts()
    reports = load_saved_reports()

    dims = val_report["dimensions"]
    target = val_report["target_distribution"]

    selected_model = (
        format_algorithm_name(artifacts.metadata["selected_algorithm"])
        if artifacts is not None
        else "Unavailable"
    )
    if artifacts is not None:
        opt_metrics = artifacts.metadata["held_out_test_metrics"]["at_optimized_threshold"]
        test_acc_str = f"{opt_metrics['accuracy'] * 100:.2f}%"
        test_count = dims["total_records"] - artifacts.metadata["dataset_dimensions"]["train_records"]
        test_note = f"Test data ({test_count} employees)"
        model_note = f"Selected via cross-validation"
    else:
        test_acc_str = "N/A"
        test_note = "Model not trained"
        model_note = "Model not loaded"

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        render_kpi_card(
            "Total Employees",
            f"{dims['total_records']:,}",
            f"Full dataset · {dims['total_columns']} cols",
            accent="indigo",
        )
    with c2:
        render_kpi_card(
            "Employees Retained",
            f"{target['no_count']:,}",
            f"{target['retained_rate_pct']:.2f}% stayed",
            accent="retained",
        )
    with c3:
        render_kpi_card(
            "Employees Who Left",
            f"{target['yes_count']:,}",
            f"{target['attrition_rate_pct']:.2f}% left",
            accent="attrition",
        )
    with c4:
        render_kpi_card(
            "Attrition Rate",
            f"{target['attrition_rate_pct']:.2f}%",
            f"Ratio {target['imbalance_ratio_majority_to_minority']}:1",
            accent="attrition",
        )
    with c5:
        render_kpi_card(
            "Best Model",
            selected_model,
            model_note,
            accent="indigo",
        )
    with c6:
        render_kpi_card(
            "Test Accuracy",
            test_acc_str,
            test_note,
            accent="retained",
        )

    st.markdown(
        '<div class="insight-strip">'
        "Employee counts above summarize the full 1,470-employee dataset. "
        "Group attrition rates below are shown from the 1,176-employee training data "
        "so the 294-employee test data remains untouched for final model evaluation."
        "</div>",
        unsafe_allow_html=True,
    )

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("Open Predict Employee", type="primary", width="stretch"):
            st.switch_page("pages/individual_prediction.py")
    with b2:
        if st.button("Open Model Comparison", width="stretch"):
            st.switch_page("pages/model_comparison.py")
    with b3:
        if st.button("Open Dataset & Analysis", width="stretch"):
            st.switch_page("pages/dataset_analysis.py")

    if model_err:
        st.warning(f"Model artifact note: {model_err}")

    st.markdown(
        '<div class="section-heading">Key Attrition Patterns</div>',
        unsafe_allow_html=True,
    )

    eda_summary = reports.get("eda_summary")
    if eda_summary:
        biv = eda_summary["training_bivariate_and_multivariate"]["bivariate_tables"]
        dept_rows = biv["Department"]
        ot_rows = biv["OverTime"]
        role_rows = biv["JobRole"]
        scope_label = "Training Data, n=1,176"
    else:
        def _quick_biv(col_name: str) -> list[dict]:
            grp = (
                df.assign(_y=(df[config.TARGET_COLUMN] == config.POSITIVE_CLASS).astype(int))
                .groupby(col_name, observed=False)["_y"]
                .agg(sample_size="count", attrition_count="sum", rate="mean")
                .reset_index()
            )
            return [
                {
                    "group": str(r[col_name]),
                    "sample_size": int(r["sample_size"]),
                    "attrition_count": int(r["attrition_count"]),
                    "attrition_rate_pct": round(float(r["rate"] * 100), 2),
                }
                for _, r in grp.iterrows()
            ]

        dept_rows = _quick_biv("Department")
        ot_rows = _quick_biv("OverTime")
        role_rows = _quick_biv("JobRole")
        scope_label = f"Full Dataset, n={len(df):,}"

    r1_c1, r1_c2 = st.columns(2, gap="large")
    with r1_c1:
        st.plotly_chart(
            _chart_attrition_distribution(target["yes_count"], target["no_count"]),
            width="stretch",
        )
    with r1_c2:
        st.plotly_chart(
            _chart_rate_bars(ot_rows, title=f"Attrition by Overtime ({scope_label})"),
            width="stretch",
        )

    r2_c1, r2_c2 = st.columns(2, gap="large")
    with r2_c1:
        st.plotly_chart(
            _chart_rate_bars(dept_rows, title=f"Attrition by Department ({scope_label})"),
            width="stretch",
        )
    with r2_c2:
        st.plotly_chart(
            _chart_rate_bars(
                role_rows,
                title=f"Attrition by Job Role ({scope_label})",
                horizontal=True,
                height=360,
            ),
            width="stretch",
        )

    st.markdown(
        '<div class="section-heading">Department & Model Summary</div>',
        unsafe_allow_html=True,
    )
    t_col1, t_col2 = st.columns(2, gap="large")
    with t_col1:
        dept_df = pd.DataFrame(dept_rows)[
            ["group", "sample_size", "attrition_count", "attrition_rate_pct"]
        ].rename(
            columns={
                "group": "Department",
                "sample_size": "Employees (n)",
                "attrition_count": "Left",
                "attrition_rate_pct": "Attrition Rate (%)",
            }
        )
        st.caption(f"Department Breakdown ({scope_label})")
        st.dataframe(dept_df, width="stretch", hide_index=True)

    with t_col2:
        if artifacts is not None:
            m_meta = artifacts.metadata
            opt = m_meta["held_out_test_metrics"]["at_optimized_threshold"]
            snap_rows = [
                {"Metric": "Selected Model", "Result": format_algorithm_name(str(m_meta["selected_algorithm"]))},
                {"Metric": "Test Accuracy", "Result": f"{opt['accuracy']*100:.2f}%"},
                {"Metric": "Precision / Recall", "Result": f"{opt['precision']*100:.2f}% / {opt['recall']*100:.2f}%"},
                {"Metric": "F1-Score", "Result": f"{opt['f1']*100:.2f}%"},
                {"Metric": "ROC-AUC", "Result": f"{opt['roc_auc']:.4f}"},
                {"Metric": "Average Precision", "Result": f"{opt['average_precision']:.4f}"},
            ]
        else:
            snap_rows = [
                {"Metric": "Model Status", "Result": "Not trained yet"},
                {"Metric": "Dataset Rows", "Result": f"{len(df):,}"},
            ]
        st.caption("Best Model Summary (Test Data, n=294)")
        st.dataframe(pd.DataFrame(snap_rows), width="stretch", hide_index=True)

    if artifacts is not None:
        with st.expander("Technical Model Details"):
            m_meta = artifacts.metadata
            st.markdown(
                f"- **Training Run ID:** `{m_meta['run_id']}`\n"
                f"- **Cross-Validation Average Precision:** `{m_meta['cv_metrics']['average_precision_mean']:.4f}`\n"
                f"- **Saved Classification Threshold:** `{m_meta['classification_threshold']:.2f}`\n"
                f"- **Dataset SHA-256:** `{meta['sha256']}`"
            )

    render_disclaimer()


render_overview_page()
