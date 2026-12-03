"""Page 5 — Batch CSV Attrition Prediction & Export."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from src.predict import PredictionError, predict_batch
from src.ui_helpers import (
    PALETTE,
    apply_plotly_theme,
    render_disclaimer,
    render_kpi_card,
    render_page_header,
    try_load_model_artifacts,
    validate_employee_form_logic,
)


@st.cache_data(show_spinner=False)
def _build_sample_and_template_csv(
    run_id: str,
    input_features: tuple[str, ...],
) -> tuple[bytes, bytes]:
    """Build a 6-row training-partition sample CSV and a blank header template CSV."""
    _ = run_id
    raw_df = pd.read_csv(config.RAW_DATASET_PATH, encoding="utf-8-sig")
    split = json.loads(config.SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    train_df = raw_df.loc[split["train_indices"]]

    yes_rows = train_df[train_df[config.TARGET_COLUMN] == config.POSITIVE_CLASS].head(3)
    no_rows = train_df[train_df[config.TARGET_COLUMN] == config.NEGATIVE_CLASS].head(3)
    sample_df = pd.concat([no_rows, yes_rows], ignore_index=True)[list(input_features)]

    sample_bytes = sample_df.to_csv(index=False).encode("utf-8")
    template_bytes = sample_df.iloc[0:0].to_csv(index=False).encode("utf-8")
    return sample_bytes, template_bytes


def inspect_batch_dataframe(
    uploaded_df: pd.DataFrame,
    feature_schema: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Validate uploaded batch CSV rows transparently without discarding records silently.

    Returns:
        ``(blocking_errors, warnings)``
    """
    errors: list[str] = []
    warnings: list[str] = []

    if uploaded_df.empty:
        errors.append("The uploaded CSV contains 0 employee rows.")
        return errors, warnings

    expected_cols = list(feature_schema["input_features"])
    missing_cols = [c for c in expected_cols if c not in uploaded_df.columns]
    if missing_cols:
        errors.append(
            f"Missing {len(missing_cols)} required feature column(s): {missing_cols}"
        )
        return errors, warnings

    # Check missing/null values row by row
    subset = uploaded_df[expected_cols]
    null_rows = subset[subset.isna().any(axis=1)]
    if not null_rows.empty:
        row_nums = [int(i) + 1 for i in null_rows.index[:10]]
        errors.append(
            f"Found missing/blank values in {len(null_rows)} row(s) (1-based rows: {row_nums}). "
            "No records were discarded—please fill missing values or remove incomplete rows before running predictions."
        )

    # Check numeric parsing, non-negativity, and career-tenure logic per row
    numeric_cols = [
        c for c in feature_schema["numeric_features"] if c in expected_cols
    ]
    bad_numeric_cols: list[str] = []
    for col in numeric_cols:
        coerced = pd.to_numeric(subset[col], errors="coerce")
        invalid_mask = subset[col].notna() & coerced.isna()
        if invalid_mask.any():
            bad_rows = [int(i) + 1 for i in subset.index[invalid_mask][:5]]
            bad_numeric_cols.append(f"{col} (rows {bad_rows})")
    if bad_numeric_cols:
        errors.append(
            f"Non-numeric values found in numeric column(s): {', '.join(bad_numeric_cols)}."
        )

    if not errors:
        # Check logical tenure relationships for each row
        logic_issues: list[str] = []
        for idx, row in subset.iterrows():
            row_errs = validate_employee_form_logic(row.to_dict())
            if row_errs:
                logic_issues.append(f"Row {int(idx) + 1}: {row_errs[0]}")
                if len(logic_issues) >= 5:
                    break
        if logic_issues:
            errors.append(
                "Logical consistency check failed on uploaded rows: " + " | ".join(logic_issues)
            )

    # Warn cleanly about unseen categorical labels (handled by OneHotEncoder ignore)
    allowed_cats = feature_schema["categorical_allowed_values"]
    unseen_notes: list[str] = []
    for col, allowed_vals in allowed_cats.items():
        if col in subset.columns:
            vals = subset[col].dropna().astype(str).str.strip()
            unseen = sorted(set(vals.unique()) - set(allowed_vals))
            if unseen:
                unseen_notes.append(f"`{col}` unseen value(s): {unseen}")
    if unseen_notes:
        warnings.append(
            "Unrecognized categorical values detected ("
            + "; ".join(unseen_notes)
            + "). The preprocessing pipeline safely ignores unseen categories via OneHotEncoder(handle_unknown='ignore')."
        )

    return errors, warnings


def _plot_batch_summary(result_df: pd.DataFrame) -> go.Figure:
    counts = result_df["predicted_label"].value_counts().reindex(["No", "Yes"], fill_value=0)
    fig = go.Figure(
        data=[
            go.Bar(
                x=["Predicted Retained (No)", "Predicted Attrition (Yes)"],
                y=[int(counts["No"]), int(counts["Yes"])],
                marker_color=[PALETTE["retained"], PALETTE["attrition"]],
                text=[f"{int(counts['No'])}", f"{int(counts['Yes'])}"],
                textposition="outside",
                textfont={"color": PALETTE["text_primary"], "size": 13},
                width=0.42,
            )
        ]
    )
    fig.update_layout(
        title="Batch Prediction Distribution",
        yaxis_title="Employee Count",
        yaxis_range=[0, max(int(counts.max()) * 1.22, 5)],
    )
    return apply_plotly_theme(fig, height=320)


def render_batch_prediction_page() -> None:
    """Render CSV download templates, upload validation, and batch predictions."""
    render_page_header(
        kicker="Bulk Scoring · CSV Upload & Export",
        title="Batch Employee Prediction",
        subtitle=(
            "Upload a CSV file matching the 27-feature model schema to score multiple employees "
            "while preserving original row order and input columns."
        ),
    )

    artifacts, model_err = try_load_model_artifacts()
    if model_err or artifacts is None:
        st.error(
            f"Prediction artifacts are unavailable: {model_err}\n\n"
            "Run `python -m src.train` from the terminal before using Batch Prediction."
        )
        return

    schema = artifacts.feature_schema
    run_id = str(artifacts.metadata["run_id"])
    sample_bytes, template_bytes = _build_sample_and_template_csv(
        run_id, tuple(schema["input_features"])
    )

    st.markdown(
        '<div class="section-heading">1. Sample CSV & Input Template</div>',
        unsafe_allow_html=True,
    )
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            label="Download Sample CSV (6 Training Records)",
            data=sample_bytes,
            file_name="sample_employees_batch.csv",
            mime="text/csv",
            width="stretch",
        )
        st.caption(
            "Contains 6 legitimate records from the training partition (3 retained, 3 attrited) "
            "formatted with the exact 27 model input columns."
        )
    with d2:
        st.download_button(
            label="Download Input Template (Headers Only)",
            data=template_bytes,
            file_name="employee_batch_template.csv",
            mime="text/csv",
            width="stretch",
        )
        st.caption(
            "Blank CSV template containing only the 27 required input column headers."
        )

    st.markdown(
        '<div class="section-heading">2. Upload CSV & Validate</div>',
        unsafe_allow_html=True,
    )
    uploaded_file = st.file_uploader(
        "Choose a CSV file for batch prediction",
        type=["csv"],
        help="CSV must contain all 27 model input features.",
    )

    if uploaded_file is None:
        st.info(
            "Upload a CSV file above (or download the Sample CSV to test the workflow in under a minute)."
        )
        render_disclaimer()
        return

    if uploaded_file.size == 0:
        st.error("The uploaded CSV file is empty (0 bytes).")
        render_disclaimer()
        return

    try:
        uploaded_df = pd.read_csv(uploaded_file, encoding="utf-8-sig")
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        st.error(f"Malformed CSV file could not be parsed: {exc}")
        render_disclaimer()
        return

    st.caption(f"Uploaded Preview (`{uploaded_file.name}` — {len(uploaded_df):,} rows × {len(uploaded_df.columns)} columns)")
    st.dataframe(uploaded_df.head(10), width="stretch")

    blocking_errors, warnings = inspect_batch_dataframe(uploaded_df, schema)
    for warn in warnings:
        st.warning(warn)

    if blocking_errors:
        for err in blocking_errors:
            st.error(err)
        render_disclaimer()
        return

    st.success(
        f"Validation passed: {len(uploaded_df):,} record(s) contain all {len(schema['input_features'])} required model features."
    )

    if st.button("Run Prediction", type="primary"):
        try:
            with st.spinner("Running batch predictions..."):
                result_df = predict_batch(uploaded_df, artifacts=artifacts)
            st.session_state["last_batch_result"] = {
                "filename": uploaded_file.name,
                "df": result_df,
            }
        except PredictionError as exc:
            st.error(f"Batch prediction error: {exc}")

    saved_batch = st.session_state.get("last_batch_result")
    if saved_batch and saved_batch.get("filename") == uploaded_file.name:
        res_df: pd.DataFrame = saved_batch["df"]
        total_n = len(res_df)
        yes_n = int((res_df["predicted_label"] == "Yes").sum())
        no_n = int((res_df["predicted_label"] == "No").sum())

        st.markdown(
            '<div class="section-heading">3. Batch Prediction Results</div>',
            unsafe_allow_html=True,
        )
        m1, m2, m3 = st.columns(3)
        with m1:
            render_kpi_card("Employees Processed", f"{total_n:,}", "Row order preserved")
        with m2:
            render_kpi_card("Predicted Attrition (Yes)", f"{yes_n:,}", f"Threshold = {artifacts.threshold_info['optimized_threshold']:.2f}", accent="attrition")
        with m3:
            render_kpi_card("Predicted Retention (No)", f"{no_n:,}", "Below decision threshold", accent="retained")

        st.plotly_chart(_plot_batch_summary(res_df), width="stretch")
        st.dataframe(res_df, width="stretch", height=380)

        out_csv = res_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Prediction Results CSV",
            data=out_csv,
            file_name="attrition_batch_predictions.csv",
            mime="text/csv",
            type="primary",
        )

    render_disclaimer()


render_batch_prediction_page()
