"""AttritionAI — Employee Attrition Intelligence (Phase 1 Foundation App).

Provides the initial workforce data-quality and attrition overview dashboard.
All displayed counts, percentages, and schema checks are computed dynamically
from the validated CSV dataset without hardcoded metrics.
"""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from src.data_loader import DatasetLoadError, load_dataset_with_metadata
from src.data_validator import validate_dataset

st.set_page_config(
    page_title=config.APP_TITLE,
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _inject_custom_styles() -> None:
    """Apply clean dark-navy and indigo dashboard styling with high contrast."""
    colors = config.THEME_COLORS
    st.markdown(
        f"""
        <style>
            .stApp {{
                background-color: {colors["navy_bg"]};
                color: {colors["text_primary"]};
            }}
            .block-container {{
                padding-top: 2rem;
                padding-bottom: 2.5rem;
                max-width: 1320px;
            }}
            .header-panel {{
                background-color: {colors["surface_bg"]};
                border: 1px solid {colors["border"]};
                border-left: 4px solid {colors["indigo_primary"]};
                border-radius: 10px;
                padding: 1.4rem 1.6rem;
                margin-bottom: 1.5rem;
            }}
            .header-kicker {{
                color: {colors["indigo_light"]};
                font-size: 0.78rem;
                font-weight: 600;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                margin-bottom: 0.35rem;
            }}
            .header-title {{
                color: {colors["text_primary"]};
                font-size: 1.85rem;
                font-weight: 700;
                margin: 0 0 0.45rem 0;
                line-height: 1.2;
            }}
            .header-subtitle {{
                color: {colors["text_secondary"]};
                font-size: 0.96rem;
                margin: 0;
                line-height: 1.5;
            }}
            .status-banner {{
                background-color: {colors["card_bg"]};
                border: 1px solid {colors["border"]};
                border-radius: 8px;
                padding: 0.85rem 1.1rem;
                margin-bottom: 1.25rem;
                display: flex;
                flex-wrap: wrap;
                justify-content: space-between;
                align-items: center;
                gap: 0.75rem;
                font-size: 0.9rem;
            }}
            .status-badge {{
                display: inline-block;
                padding: 0.22rem 0.65rem;
                border-radius: 999px;
                font-size: 0.78rem;
                font-weight: 600;
                letter-spacing: 0.04em;
                background-color: rgba(99, 102, 241, 0.18);
                color: {colors["indigo_light"]};
                border: 1px solid {colors["indigo_primary"]};
            }}
            .status-badge-error {{
                background-color: rgba(244, 63, 94, 0.16);
                color: #FDA4AF;
                border-color: {colors["attrition_coral"]};
            }}
            .kpi-card {{
                background-color: {colors["card_bg"]};
                border: 1px solid {colors["border"]};
                border-radius: 10px;
                padding: 1.05rem 1.15rem;
                height: 100%;
            }}
            .kpi-label {{
                color: {colors["text_secondary"]};
                font-size: 0.8rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                margin-bottom: 0.4rem;
            }}
            .kpi-value {{
                color: {colors["text_primary"]};
                font-size: 1.75rem;
                font-weight: 700;
                line-height: 1.15;
                margin-bottom: 0.25rem;
            }}
            .kpi-note {{
                color: {colors["text_secondary"]};
                font-size: 0.8rem;
            }}
            .section-heading {{
                color: {colors["text_primary"]};
                font-size: 1.15rem;
                font-weight: 600;
                margin-top: 1.5rem;
                margin-bottom: 0.75rem;
                padding-bottom: 0.35rem;
                border-bottom: 1px solid {colors["border"]};
            }}
            .disclaimer-box {{
                background-color: {colors["surface_bg"]};
                border: 1px solid {colors["border"]};
                border-radius: 8px;
                padding: 0.85rem 1.1rem;
                color: {colors["text_secondary"]};
                font-size: 0.84rem;
                margin-top: 1.75rem;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi_card(label: str, value: str, note: str) -> None:
    """Render a consistent metric card."""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _build_attrition_chart(yes_count: int, no_count: int, total: int) -> go.Figure:
    """Build an accessible Plotly bar chart of observed Attrition classes."""
    colors = config.THEME_COLORS
    categories = ["Retained (No)", "Left Organization (Yes)"]
    counts = [no_count, yes_count]
    percentages = [
        round((count / total) * 100, 2) if total else 0.0 for count in counts
    ]
    bar_colors = [colors["indigo_primary"], colors["attrition_coral"]]

    fig = go.Figure(
        data=[
            go.Bar(
                x=categories,
                y=counts,
                marker_color=bar_colors,
                text=[f"{c:,} ({p:.2f}%)" for c, p in zip(counts, percentages)],
                textposition="outside",
                textfont={"color": colors["text_primary"], "size": 13},
                width=0.45,
            )
        ]
    )
    fig.update_layout(
        title={
            "text": "Observed Employee Attrition Distribution",
            "font": {"color": colors["text_primary"], "size": 16},
        },
        paper_bgcolor=colors["card_bg"],
        plot_bgcolor=colors["card_bg"],
        font={"color": colors["text_secondary"], "family": "sans-serif"},
        margin={"l": 40, "r": 30, "t": 55, "b": 45},
        height=360,
        xaxis={
            "showgrid": False,
            "tickfont": {"color": colors["text_primary"], "size": 13},
        },
        yaxis={
            "title": "Employee Count",
            "gridcolor": colors["border"],
            "zerolinecolor": colors["border"],
            "range": [0, max(counts) * 1.18 if counts else 10],
        },
    )
    return fig


@st.cache_data(show_spinner=False)
def _load_and_validate(dataset_path: str):
    """Load the canonical dataset and compute its validation summary."""
    dataframe, metadata = load_dataset_with_metadata(dataset_path)
    report = validate_dataset(dataframe, metadata)
    return dataframe, metadata, report


def main() -> None:
    """Render the Phase 1 AttritionAI foundation dashboard."""
    _inject_custom_styles()

    st.markdown(
        f"""
        <div class="header-panel">
            <div class="header-kicker">Project ID {config.PROJECT_ID} · Phase 1 Foundation</div>
            <h1 class="header-title">{config.APP_TITLE}</h1>
            <p class="header-subtitle">{config.APP_SUBTITLE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        dataframe, metadata, report = _load_and_validate(str(config.RAW_DATASET_PATH))
    except DatasetLoadError as exc:
        st.markdown(
            """
            <div class="status-banner">
                <span><strong>Dataset Status:</strong> Unavailable</span>
                <span class="status-badge status-badge-error">LOAD FAILED</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.error(
            f"Unable to load the employee attrition dataset: {exc}\n\n"
            f"Place the unmodified CSV file at `{config.RAW_DATASET_PATH}` and reload."
        )
        return

    dims = report["dimensions"]
    target = report["target_distribution"]
    qual = report["data_quality"]
    groups = report["schema"]["feature_groups"]

    status_label = "VALIDATED" if report["is_valid"] else "VALIDATION ISSUES"
    badge_class = "status-badge" if report["is_valid"] else "status-badge status-badge-error"
    sha_short = str(metadata.get("sha256", ""))[:12]

    st.markdown(
        f"""
        <div class="status-banner">
            <div>
                <strong>Dataset Source:</strong> <code>{metadata.get("relative_path")}</code>
                &nbsp;|&nbsp; <strong>SHA-256:</strong> <code>{sha_short}...</code>
                &nbsp;|&nbsp; <strong>Size:</strong> {metadata.get("file_size_bytes", 0):,} bytes
            </div>
            <span class="{badge_class}">{status_label}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if report["errors"]:
        for err in report["errors"]:
            st.error(err)

    # Key workforce KPIs (100% derived from loaded dataset)
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        _render_kpi_card(
            "Total Employees",
            f"{dims['total_records']:,}",
            f"{dims['total_columns']} total columns",
        )
    with col2:
        _render_kpi_card(
            "Predictor Features",
            f"{dims['predictor_column_count']}",
            f"Target: {dims['target_column'] or 'Missing'}",
        )
    with col3:
        _render_kpi_card(
            "Employees Left",
            f"{target['yes_count']:,}",
            "Attrition = Yes",
        )
    with col4:
        _render_kpi_card(
            "Employees Retained",
            f"{target['no_count']:,}",
            "Attrition = No",
        )
    with col5:
        _render_kpi_card(
            "Attrition Rate",
            f"{target['attrition_rate_pct']:.2f}%",
            f"Imbalance {target['imbalance_ratio_majority_to_minority']}:1",
        )

    st.markdown(
        '<div class="section-heading">Attrition Distribution & Data Quality Summary</div>',
        unsafe_allow_html=True,
    )

    chart_col, summary_col = st.columns([1.25, 1.0], gap="large")
    with chart_col:
        fig = _build_attrition_chart(
            yes_count=target["yes_count"],
            no_count=target["no_count"],
            total=dims["total_records"],
        )
        st.plotly_chart(fig, width="stretch")

    with summary_col:
        constant_names = [item["column"] for item in qual["constant_columns"]]
        summary_rows = [
            {"Check": "Missing Cells", "Observed Result": str(qual["total_missing_cells"])},
            {"Check": "Duplicate Rows", "Observed Result": str(qual["duplicate_rows"])},
            {
                "Check": "Constant Columns",
                "Observed Result": ", ".join(constant_names) if constant_names else "None",
            },
            {
                "Check": "Identifier Columns",
                "Observed Result": ", ".join(
                    report["preprocessing_recommendations"]["drop_identifier_columns"]
                )
                or "None",
            },
            {
                "Check": "Numerical Features",
                "Observed Result": str(len(groups["numerical_features"])),
            },
            {
                "Check": "Categorical Features",
                "Observed Result": str(len(groups["categorical_features"])),
            },
            {
                "Check": "Binary Predictors",
                "Observed Result": str(len(groups["binary_features"])),
            },
            {
                "Check": "Ordinal Features (Doc)",
                "Observed Result": str(len(groups["ordinal_features"])),
            },
        ]
        st.dataframe(
            pd.DataFrame(summary_rows),
            width="stretch",
            hide_index=True,
            height=360,
        )

    if report["warnings"]:
        with st.expander("Preprocessing Notes & Validation Warnings", expanded=True):
            for warning in report["warnings"]:
                st.warning(warning)

    st.markdown(
        '<div class="section-heading">Dataset Preview & Key Column Inspection</div>',
        unsafe_allow_html=True,
    )

    tab_preview, tab_columns = st.tabs(["Sample Employee Records", "Key Column Summary"])
    with tab_preview:
        preview_rows = st.slider(
            "Number of rows to preview",
            min_value=5,
            max_value=min(50, len(dataframe)),
            value=10,
            step=5,
        )
        st.dataframe(dataframe.head(preview_rows), width="stretch")

    with tab_columns:
        key_rows = []
        for col_name, info in report["key_column_inspection"].items():
            if not info.get("present"):
                key_rows.append(
                    {
                        "Column": col_name,
                        "Dtype": "N/A",
                        "Missing": "N/A",
                        "Unique": "N/A",
                        "Summary": "Not present",
                    }
                )
                continue
            if "min" in info:
                summary_text = (
                    f"min={info['min']}, max={info['max']}, mean={info['mean']}"
                )
            else:
                summary_text = ", ".join(
                    f"{k}: {v}" for k, v in info.get("top_values", {}).items()
                )
            key_rows.append(
                {
                    "Column": col_name,
                    "Dtype": info["dtype"],
                    "Missing": info["missing_count"],
                    "Unique": info["unique_count"],
                    "Summary": summary_text,
                }
            )
        st.dataframe(pd.DataFrame(key_rows), width="stretch", hide_index=True)

    _render_model_status_section()

    st.markdown(
        f'<div class="disclaimer-box">{config.APP_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )


def _render_model_status_section() -> None:
    """Display read-only Phase 2 model artifact availability without triggering training."""
    st.markdown(
        '<div class="section-heading">Trained ML Artifact Status (Read-Only)</div>',
        unsafe_allow_html=True,
    )
    if not config.MODEL_METADATA_PATH.exists() or not config.BEST_MODEL_PATH.exists():
        st.info(
            "No trained model artifact is currently loaded. Run `python -m src.train` "
            "from the terminal to generate Phase 2 model artifacts."
        )
        return

    try:
        meta = json.loads(config.MODEL_METADATA_PATH.read_text(encoding="utf-8"))
        opt = meta["held_out_test_metrics"]["at_optimized_threshold"]
        st.markdown(
            f"""
            <div class="status-banner">
                <div>
                    <strong>Champion Model:</strong> <code>{meta['selected_algorithm']}</code>
                    &nbsp;|&nbsp; <strong>Run ID:</strong> <code>{meta['run_id']}</code>
                    &nbsp;|&nbsp; <strong>Threshold:</strong> <code>{meta['classification_threshold']:.2f}</code>
                    &nbsp;|&nbsp; <strong>Test AP:</strong> <code>{opt['average_precision']:.4f}</code>
                    &nbsp;|&nbsp; <strong>Test ROC-AUC:</strong> <code>{opt['roc_auc']:.4f}</code>
                    &nbsp;|&nbsp; <strong>Test F1:</strong> <code>{opt['f1']:.4f}</code>
                </div>
                <span class="status-badge">ARTIFACT READY</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        st.warning(f"Model metadata file exists but could not be parsed cleanly: {exc}")


if __name__ == "__main__":
    main()
