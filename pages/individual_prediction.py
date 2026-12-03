"""Page 4 — Individual Employee Attrition Prediction & SHAP Explanation."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from src.explainability import ExplainabilityError, explain_individual_prediction
from src.predict import PredictionError, predict_single
from src.ui_helpers import (
    ORDINAL_DISPLAY_OPTIONS,
    PALETTE,
    apply_plotly_theme,
    format_algorithm_name,
    get_cached_shap_bundle,
    get_default_employee_inputs,
    get_demo_employee_profiles,
    render_disclaimer,
    render_kpi_card,
    render_page_header,
    try_load_model_artifacts,
    validate_employee_form_logic,
)

JOB_INFO_FIELDS = (
    "Department",
    "JobRole",
    "JobLevel",
    "BusinessTravel",
    "Education",
    "EducationField",
)

SALARY_FIELDS = (
    "MonthlyIncome",
    "DailyRate",
    "HourlyRate",
    "MonthlyRate",
    "PercentSalaryHike",
    "StockOptionLevel",
)

EXPERIENCE_FIELDS = (
    "TotalWorkingYears",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
    "NumCompaniesWorked",
    "TrainingTimesLastYear",
)

WORKPLACE_FIELDS = (
    "OverTime",
    "DistanceFromHome",
    "JobSatisfaction",
    "EnvironmentSatisfaction",
    "WorkLifeBalance",
    "RelationshipSatisfaction",
    "JobInvolvement",
    "PerformanceRating",
)

FIELD_LABELS: dict[str, str] = {
    "Department": "Department",
    "JobRole": "Job Role",
    "JobLevel": "Job Level",
    "BusinessTravel": "Business Travel",
    "Education": "Education Level",
    "EducationField": "Education Field",
    "MonthlyIncome": "Monthly Income (USD)",
    "DailyRate": "Daily Rate",
    "HourlyRate": "Hourly Rate",
    "MonthlyRate": "Monthly Rate",
    "PercentSalaryHike": "Percent Salary Hike (%)",
    "StockOptionLevel": "Stock Option Level",
    "TotalWorkingYears": "Total Working Years",
    "YearsAtCompany": "Years at Company",
    "YearsInCurrentRole": "Years in Current Role",
    "YearsSinceLastPromotion": "Years Since Last Promotion",
    "YearsWithCurrManager": "Years With Current Manager",
    "NumCompaniesWorked": "Number of Companies Worked",
    "TrainingTimesLastYear": "Training Times Last Year",
    "OverTime": "Overtime",
    "DistanceFromHome": "Distance From Home (miles)",
    "JobSatisfaction": "Job Satisfaction",
    "EnvironmentSatisfaction": "Environment Satisfaction",
    "WorkLifeBalance": "Work-Life Balance",
    "RelationshipSatisfaction": "Relationship Satisfaction",
    "JobInvolvement": "Job Involvement",
    "PerformanceRating": "Performance Rating",
}


def _sync_form_state(values: dict, source_label: str | None = None) -> None:
    """Populate session_state keys cleanly for all 27 model input widgets."""
    for col, val in values.items():
        st.session_state[f"pred_input_{col}"] = val
    st.session_state["pred_active_profile_note"] = source_label


def _ensure_form_initialized(feature_schema: dict) -> None:
    """Initialize form widget state on first visit without overwriting user edits."""
    if "pred_form_initialized" not in st.session_state:
        defaults = get_default_employee_inputs(feature_schema)
        _sync_form_state(defaults, source_label=None)
        st.session_state["pred_form_initialized"] = True


def _render_field_widget(col: str, feature_schema: dict) -> None:
    """Render an appropriate, accessible input widget for a single schema feature."""
    label = FIELD_LABELS.get(col, col)
    key = f"pred_input_{col}"
    allowed = feature_schema["categorical_allowed_values"]
    ranges = feature_schema["numeric_reference_ranges"]

    if col in allowed:
        options = allowed[col]
        if st.session_state.get(key) not in options:
            st.session_state[key] = options[0]
        st.selectbox(label, options=options, key=key)
    elif col in ORDINAL_DISPLAY_OPTIONS:
        mapping = ORDINAL_DISPLAY_OPTIONS[col]
        options = list(mapping.keys())
        if st.session_state.get(key) not in options:
            st.session_state[key] = options[0]
        st.selectbox(
            label,
            options=options,
            format_func=lambda v, m=mapping: m[v],
            key=key,
        )
    else:
        ref = ranges.get(col, {"min": 0, "max": 100000, "median": 0})
        min_v = 0
        # Allow reasonable headroom above training max while preventing absurd entries
        max_v = int(max(ref["max"] * 2, 100))
        cur_val = int(st.session_state.get(key, round(float(ref["median"]))))
        cur_val = max(min_v, min(cur_val, max_v))
        st.session_state[key] = cur_val
        st.number_input(label, min_value=min_v, max_value=max_v, step=1, key=key)


def _plot_probability_bullet(
    prob: float,
    threshold: float,
    low_max: float,
    moderate_max: float,
) -> go.Figure:
    """Visualize estimated attrition probability against decision threshold and risk bands."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=[low_max * 100],
            y=["Probability"],
            orientation="h",
            marker_color="rgba(52, 211, 153, 0.25)",
            name=f"Low Band (< {low_max*100:.0f}%)",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Bar(
            x=[(moderate_max - low_max) * 100],
            y=["Probability"],
            orientation="h",
            marker_color="rgba(251, 191, 36, 0.25)",
            name=f"Moderate Band ({low_max*100:.0f}%–<{moderate_max*100:.0f}%)",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Bar(
            x=[(1.0 - moderate_max) * 100],
            y=["Probability"],
            orientation="h",
            marker_color="rgba(251, 113, 133, 0.25)",
            name=f"High Band (>= {moderate_max*100:.0f}%)",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[prob * 100],
            y=["Probability"],
            mode="markers+text",
            marker={
                "size": 16,
                "color": PALETTE["attrition"] if prob >= threshold else PALETTE["retained"],
                "line": {"color": PALETTE["text_primary"], "width": 2},
            },
            text=[f"{prob * 100:.2f}%"],
            textposition="top center",
            cliponaxis=False,
            textfont={"color": PALETTE["text_primary"], "size": 13},
            name="Estimated Attrition Probability",
            hovertemplate="Estimated Attrition Probability: %{x:.2f}%<extra></extra>",
        )
    )
    fig.add_vline(
        x=threshold * 100,
        line_dash="dash",
        line_width=2.2,
        line_color=PALETTE["indigo_light"],
        annotation_text=f"Threshold ({threshold * 100:.0f}%)",
        annotation_position="bottom right",
        annotation_font_color=PALETTE["indigo_light"],
    )
    fig.update_layout(
        barmode="stack",
        title="Probability vs. Threshold & Risk Bands",
        xaxis={"title": "Probability (%)", "range": [0, 106]},
        yaxis={"showticklabels": False},
        showlegend=True,
    )
    return apply_plotly_theme(fig, height=240)


def _plot_individual_shap(contrib_df: pd.DataFrame) -> go.Figure:
    """Plot top individual SHAP contributions in log-odds space."""
    ordered = contrib_df.sort_values("abs_shap_logit", ascending=True).copy()
    colors = [
        PALETTE["attrition"] if v > 0 else PALETTE["retained"]
        for v in ordered["shap_logit"]
    ]
    labels = [
        f"{r['display_name']} = {r['feature_value']}"
        for _, r in ordered.iterrows()
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                x=ordered["shap_logit"],
                y=labels,
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.3f}" for v in ordered["shap_logit"]],
                textposition="outside",
                cliponaxis=False,
                textfont={"color": PALETTE["text_primary"], "size": 11},
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "SHAP Contribution: %{x:+.4f} log-odds<extra></extra>"
                ),
            )
        ]
    )
    max_abs = max(float(ordered["abs_shap_logit"].max()), 0.2)
    fig.add_vline(x=0, line_color=PALETTE["text_muted"], line_width=1)
    fig.update_layout(
        title="Top SHAP Contributions (Log-Odds Units)",
        xaxis_title="SHAP Log-Odds",
        xaxis_range=[-max_abs * 1.55, max_abs * 1.55],
    )
    return apply_plotly_theme(fig, height=400)


def render_individual_prediction_page() -> None:
    """Render the 27-feature employee prediction form, example loaders, and SHAP output."""
    render_page_header(
        kicker="Interactive Inference · Single Employee Assessment",
        title="Predict Employee Attrition",
        subtitle=(
            "Enter the 27 model input attributes (or load a training-partition demonstration profile) "
            "to estimate attrition probability and inspect SHAP feature contributions."
        ),
    )

    artifacts, model_err = try_load_model_artifacts()
    if model_err or artifacts is None:
        st.error(
            f"Prediction artifacts are unavailable: {model_err}\n\n"
            "Run `python -m src.train` from the terminal before using Predict Employee."
        )
        return

    feature_schema = artifacts.feature_schema
    _ensure_form_initialized(feature_schema)
    run_id = str(artifacts.metadata["run_id"])

    # Demonstration Example Profile Controls
    st.markdown(
        '<div class="section-heading">Demonstration Profiles & Form Controls</div>',
        unsafe_allow_html=True,
    )
    b1, b2, b3, b4 = st.columns([1, 1, 1, 1.2])
    with b1:
        if st.button("Load Low-Risk Example", width="stretch"):
            profiles = get_demo_employee_profiles(run_id)
            low_p = profiles["low_risk"]
            _sync_form_state(
                low_p["features"],
                source_label=(
                    f"Loaded Low-Risk Demonstration Example (training partition row "
                    f"#{low_p['source_row_index']}, historical Attrition={low_p['actual_attrition']})."
                ),
            )
            st.session_state.pop("last_prediction_result", None)
            st.rerun()
    with b2:
        if st.button("Load High-Risk Example", width="stretch"):
            profiles = get_demo_employee_profiles(run_id)
            high_p = profiles["high_risk"]
            _sync_form_state(
                high_p["features"],
                source_label=(
                    f"Loaded High-Risk Demonstration Example (training partition row "
                    f"#{high_p['source_row_index']}, historical Attrition={high_p['actual_attrition']})."
                ),
            )
            st.session_state.pop("last_prediction_result", None)
            st.rerun()
    with b3:
        if st.button("Reset Form", width="stretch"):
            _sync_form_state(
                get_default_employee_inputs(feature_schema),
                source_label=None,
            )
            st.session_state.pop("last_prediction_result", None)
            st.rerun()
    with b4:
        predict_clicked = st.button("Predict Attrition", type="primary", width="stretch")

    profile_note = st.session_state.get("pred_active_profile_note")
    if profile_note:
        st.info(
            f"**Demonstration Profile Active:** {profile_note} "
            "Example profiles are illustrative training records, not independent accuracy proof."
        )

    # Four Understandable Input Sections (exact 27 base inputs)
    with st.expander("1. Job Information (6 features)", expanded=True):
        cols = st.columns(3)
        for idx, field in enumerate(JOB_INFO_FIELDS):
            with cols[idx % 3]:
                _render_field_widget(field, feature_schema)

    with st.expander("2. Salary & Compensation (6 features)", expanded=True):
        cols = st.columns(3)
        for idx, field in enumerate(SALARY_FIELDS):
            with cols[idx % 3]:
                _render_field_widget(field, feature_schema)

    with st.expander("3. Experience & Career (7 features)", expanded=True):
        cols = st.columns(3)
        for idx, field in enumerate(EXPERIENCE_FIELDS):
            with cols[idx % 3]:
                _render_field_widget(field, feature_schema)

    with st.expander("4. Workplace Conditions & Satisfaction (8 features)", expanded=True):
        cols = st.columns(3)
        for idx, field in enumerate(WORKPLACE_FIELDS):
            with cols[idx % 3]:
                _render_field_widget(field, feature_schema)

    # Assemble current payload from session_state
    current_payload = {
        col: st.session_state[f"pred_input_{col}"]
        for col in feature_schema["input_features"]
    }

    if predict_clicked:
        logic_errors = validate_employee_form_logic(current_payload)
        if logic_errors:
            for err in logic_errors:
                st.error(err)
        else:
            try:
                with st.spinner("Running prediction and computing SHAP contributions..."):
                    pred_out = predict_single(current_payload, artifacts=artifacts)
                    shap_out = None
                    shap_err = None
                    try:
                        bundle = get_cached_shap_bundle(
                            run_id,
                            config.BEST_MODEL_PATH.stat().st_mtime,
                        )
                        shap_out = explain_individual_prediction(
                            bundle,
                            artifacts.model,
                            pd.DataFrame([current_payload]),
                            top_n=10,
                        )
                    except (ExplainabilityError, Exception) as exc:
                        shap_err = str(exc)

                    st.session_state["last_prediction_result"] = {
                        "prediction": pred_out,
                        "shap": shap_out,
                        "shap_error": shap_err,
                    }
            except PredictionError as exc:
                st.error(f"Prediction failed validation: {exc}")

    # Display persisted result across reruns
    saved = st.session_state.get("last_prediction_result")
    if saved:
        res = saved["prediction"]
        shap_out = saved.get("shap")
        shap_err = saved.get("shap_error")
        thr_info = artifacts.threshold_info
        risk_bands = thr_info["risk_bands"]

        st.markdown(
            '<div class="section-heading">Prediction Output</div>',
            unsafe_allow_html=True,
        )

        is_yes = res["predicted_label"] == "Yes"
        hero_cls = "prediction-hero-yes" if is_yes else "prediction-hero-no"
        verdict_text = (
            "Predicted Attrition: YES (Above Saved Threshold)"
            if is_yes
            else "Predicted Attrition: NO (Below Saved Threshold)"
        )
        verdict_pill = "pill-danger" if is_yes else "pill-ok"
        risk_pill = {
            "Low": "pill-ok",
            "Moderate": "pill-warn",
            "High": "pill-danger",
        }.get(res["risk_level"], "pill-accent")

        st.markdown(
            f"""
            <div class="prediction-hero {hero_cls}">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                    <span style="font-size:1.15rem; font-weight:700;">{verdict_text}</span>
                    <div>
                        <span class="status-pill {verdict_pill}">Class: {res['predicted_label']}</span>
                        &nbsp;
                        <span class="status-pill {risk_pill}">Illustrative Risk: {res['risk_level']}</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            render_kpi_card(
                "Attrition Probability",
                f"{res['attrition_probability'] * 100:.2f}%",
                "Model-estimated P(Attrition=Yes)",
                accent="attrition" if is_yes else "indigo",
            )
        with k2:
            render_kpi_card(
                "Retention Probability",
                f"{res['retention_probability'] * 100:.2f}%",
                "Model-estimated P(Attrition=No)",
                accent="retained",
            )
        with k3:
            render_kpi_card(
                "Binary Classification",
                res["predicted_label"],
                f"Using threshold {res['decision_threshold']:.2f}",
                accent="attrition" if is_yes else "retained",
            )
        with k4:
            render_kpi_card(
                "Illustrative Risk Band",
                res["risk_level"],
                f"Low <{risk_bands['low_max']*100:.0f}% · Mod <{risk_bands['moderate_max']*100:.0f}% · High >={risk_bands['moderate_max']*100:.0f}%",
            )
        with k5:
            render_kpi_card(
                "Selected Model",
                format_algorithm_name(res["model_name"]),
                f"Saved threshold = {res['decision_threshold']:.2f}",
            )

        st.plotly_chart(
            _plot_probability_bullet(
                prob=res["attrition_probability"],
                threshold=res["decision_threshold"],
                low_max=float(risk_bands["low_max"]),
                moderate_max=float(risk_bands["moderate_max"]),
            ),
            width="stretch",
        )

        st.caption(
            f"**Probability vs. Threshold vs. Risk Band:** The estimated probability "
            f"(`{res['attrition_probability'] * 100:.2f}%`) is compared against the saved decision threshold "
            f"(`{res['decision_threshold']:.2f}`) to assign the binary prediction (`{res['predicted_label']}`). "
            f"The illustrative risk category (`{res['risk_level']}`) uses separate visual bands "
            f"(`<{risk_bands['low_max']*100:.0f}%`, `{risk_bands['low_max']*100:.0f}%–<{risk_bands['moderate_max']*100:.0f}%`, "
            f"`>={risk_bands['moderate_max']*100:.0f}%`). For example, a 52% probability is classified as `Yes` at "
            f"threshold `{res['decision_threshold']:.2f}` while falling in the illustrative `Moderate` band."
        )

        # Individual SHAP Explanation Section
        st.markdown(
            '<div class="section-heading">Why Did the Model Make This Prediction? (SHAP Explanation)</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "**SHAP helps us understand which employee characteristics contributed most to the model's prediction.** "
            "Values are measured in **log-odds (logit) units**, not direct percentage-point probability shifts, and "
            "do not prove real-world causation."
        )

        if shap_err:
            st.warning(
                f"SHAP explanation could not be generated ({shap_err}). "
                "The numeric prediction above remains valid."
            )
        elif shap_out is not None:
            top_df = shap_out["top_contributions"]
            st.plotly_chart(_plot_individual_shap(top_df), width="stretch")

            table_show = top_df[
                ["display_name", "feature_value", "shap_logit", "explanation"]
            ].rename(
                columns={
                    "display_name": "Feature",
                    "feature_value": "Employee Value",
                    "shap_logit": "SHAP (Log-Odds)",
                    "explanation": "Plain-English Interpretation",
                }
            )
            table_show["SHAP (Log-Odds)"] = table_show["SHAP (Log-Odds)"].map(
                lambda v: f"{v:+.4f}"
            )
            st.dataframe(table_show, width="stretch", hide_index=True)

            st.caption(
                f"SHAP Verification (Log-Odds Space): Base logit `{shap_out['base_value_logit']:+.4f}` + "
                f"sum of feature contributions `{shap_out['shap_sum_logit']:+.4f}` = "
                f"final logit `{shap_out['final_logit']:+.4f}` → Sigmoid probability "
                f"`{shap_out['reconstructed_probability'] * 100:.2f}%` "
                f"(model probability `{shap_out['model_probability'] * 100:.2f}%`)."
            )

    render_disclaimer()


render_individual_prediction_page()
