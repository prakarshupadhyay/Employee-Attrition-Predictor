"""Page 3 — Multi-Model Comparison, Held-Out Evaluation & Global SHAP."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_auc_score, roc_curve

import config
from src.preprocessing import split_features_and_target
from src.ui_helpers import (
    PALETTE,
    apply_plotly_theme,
    format_algorithm_name,
    get_cached_global_shap,
    load_saved_reports,
    render_disclaimer,
    render_kpi_card,
    render_page_header,
    try_load_dataset,
    try_load_model_artifacts,
)


@st.cache_data(show_spinner=False)
def _compute_frozen_roc_curves(run_id: str) -> list[dict]:
    """Compute ROC curve coordinates from frozen candidate pipelines on held-out test rows."""
    _ = run_id
    raw_df = pd.read_csv(config.RAW_DATASET_PATH, encoding="utf-8-sig")
    split = json.loads(config.SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    test_df = raw_df.loc[split["test_indices"]]
    X_test, y_test = split_features_and_target(test_df, include_sensitive=False)

    curves: list[dict] = []
    if not config.CANDIDATE_MODELS_DIR.exists():
        return curves

    for job_path in sorted(config.CANDIDATE_MODELS_DIR.glob("*.joblib")):
        model_name = job_path.stem
        pipe = joblib.load(job_path)
        probs = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_val = float(roc_auc_score(y_test, probs))
        curves.append(
            {
                "model": model_name,
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "roc_auc": auc_val,
            }
        )
    return curves


def _plot_model_comparison_bar(comp_df: pd.DataFrame) -> go.Figure:
    base_rows = comp_df[~comp_df["model"].str.contains("Optimized Threshold")].copy()
    fig = go.Figure(
        data=[
            go.Bar(
                name="Average Precision (PR)",
                x=base_rows["model"],
                y=base_rows["average_precision"],
                marker_color=PALETTE["indigo"],
                text=[f"{v:.3f}" for v in base_rows["average_precision"]],
                textposition="outside",
            ),
            go.Bar(
                name="ROC-AUC",
                x=base_rows["model"],
                y=base_rows["roc_auc"],
                marker_color=PALETTE["retained"],
                text=[f"{v:.3f}" for v in base_rows["roc_auc"]],
                textposition="outside",
            ),
            go.Bar(
                name="F1-Score (thr=0.50)",
                x=base_rows["model"],
                y=base_rows["f1"],
                marker_color=PALETTE["warning"],
                text=[f"{v:.3f}" for v in base_rows["f1"]],
                textposition="outside",
            ),
        ]
    )
    fig.update_layout(
        barmode="group",
        title="Held-Out Test Comparison Across All Six Classifiers (n = 294)",
        yaxis_title="Score",
        yaxis_range=[0, 1.08],
    )
    return apply_plotly_theme(fig, height=390)


def _plot_confusion_matrix_heatmap(
    tn: int,
    fp: int,
    fn: int,
    tp: int,
    title: str,
) -> go.Figure:
    z = [[tn, fp], [fn, tp]]
    text = [
        [f"TN: {tn}", f"FP: {fp}"],
        [f"FN: {fn}", f"TP: {tp}"],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted: No", "Predicted: Yes"],
            y=["Actual: No", "Actual: Yes"],
            text=text,
            texttemplate="%{text}",
            textfont={"size": 14, "color": PALETTE["text_primary"]},
            colorscale=[[0.0, PALETTE["elevated"]], [1.0, PALETTE["indigo"]]],
            showscale=False,
            hovertemplate="%{y} | %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig.update_layout(title=title, yaxis_autorange="reversed")
    return apply_plotly_theme(fig, height=340)


def _plot_global_shap(global_df: pd.DataFrame) -> go.Figure:
    ordered = global_df.sort_values("mean_abs_shap_logit", ascending=True)
    fig = go.Figure(
        data=[
            go.Bar(
                x=ordered["mean_abs_shap_logit"],
                y=ordered["display_name"],
                orientation="h",
                marker_color=PALETTE["indigo_light"],
                text=[f"{v:.3f}" for v in ordered["mean_abs_shap_logit"]],
                textposition="outside",
                textfont={"color": PALETTE["text_primary"], "size": 11},
                hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f} log-odds<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title="Top 10 Global Feature Influences — Mean |SHAP| (Log-Odds, Training Data)",
        xaxis_title="Mean |SHAP Contribution| (log-odds magnitude)",
        xaxis_range=[0, ordered["mean_abs_shap_logit"].max() * 1.22],
    )
    return apply_plotly_theme(fig, height=390)


def render_model_comparison_page() -> None:
    """Render Model Comparison, Held-Out Diagnostics & Global SHAP."""
    render_page_header(
        kicker="Model Evaluation · 5-Fold CV & Held-Out Test Diagnostics",
        title="Model Comparison & Explainability",
        subtitle=(
            "Compare all six evaluated classifiers, inspect confusion matrices and ROC curves, "
            "and understand why Logistic Regression was selected for this imbalanced dataset."
        ),
    )

    artifacts, model_err = try_load_model_artifacts()
    reports = load_saved_reports()
    _, _, _, _ = try_load_dataset()

    if model_err or artifacts is None or "comparison_df" not in reports:
        st.error(
            "Model comparison artifacts are unavailable. "
            "Run `python -m src.train` from the terminal to generate trained models and reports."
        )
        return

    meta = artifacts.metadata
    comp_df: pd.DataFrame = reports["comparison_df"]
    cv_df: pd.DataFrame | None = reports.get("cv_df")
    opt = meta["held_out_test_metrics"]["at_optimized_threshold"]
    def_m = meta["held_out_test_metrics"]["at_default_0_50"]
    run_id = str(meta["run_id"])

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Selected Champion", format_algorithm_name(str(meta["selected_algorithm"])), f"C={meta['hyperparameters']['C']}, solver={meta['hyperparameters']['solver']}")
    with c2:
        render_kpi_card("Train CV Avg. Precision", f"{meta['cv_metrics']['average_precision_mean']:.4f}", "Primary CV ranking metric")
    with c3:
        render_kpi_card("Test Avg. Precision", f"{opt['average_precision']:.4f}", f"ROC-AUC {opt['roc_auc']:.4f}", accent="retained")
    with c4:
        render_kpi_card("Test F1 (thr=0.37)", f"{opt['f1']*100:.2f}%", f"vs {def_m['f1']*100:.2f}% at thr=0.50", accent="retained")
    with c5:
        render_kpi_card("Saved Threshold", f"{meta['classification_threshold']:.2f}", "Optimized on Train OOF F1")

    st.info(
        "**Baseline vs. Candidate Models:** `DummyClassifier` always predicts the majority class (`No`), "
        "achieving 84.01% test accuracy with **0.00% recall** (0 leavers detected). It is included strictly "
        "as a reference baseline—demonstrating why accuracy alone is insufficient on an imbalanced (16.12% attrition) dataset."
    )

    # Toggle / Tabs between Held-Out Test & 5-Fold Training CV
    tab_test, tab_cv = st.tabs(
        ["Held-Out Test Results (n = 294)", "5-Fold Training Cross-Validation (n = 1,176)"]
    )

    with tab_test:
        display_test = comp_df[
            [
                "model",
                "threshold",
                "is_selected_champion",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "average_precision",
            ]
        ].rename(
            columns={
                "model": "Model",
                "threshold": "Threshold",
                "is_selected_champion": "Selected Champion",
                "accuracy": "Accuracy",
                "precision": "Precision",
                "recall": "Recall",
                "f1": "F1-Score",
                "roc_auc": "ROC-AUC",
                "average_precision": "Avg. Precision",
            }
        )
        st.dataframe(
            display_test,
            width="stretch",
            hide_index=True,
            column_config={"Model": st.column_config.TextColumn("Model", width="large")},
        )

    with tab_cv:
        if cv_df is not None:
            tuned_cv = cv_df[cv_df["stage"] == "Tuned CV (5-Fold)"].copy()
            dummy_cv = cv_df[cv_df["model"] == "DummyClassifier"].copy()
            cv_show = pd.concat([dummy_cv, tuned_cv], ignore_index=True)[
                [
                    "model",
                    "stage",
                    "accuracy_mean",
                    "precision_mean",
                    "recall_mean",
                    "f1_mean",
                    "roc_auc_mean",
                    "average_precision_mean",
                    "average_precision_std",
                ]
            ].rename(
                columns={
                    "model": "Model",
                    "stage": "CV Stage",
                    "accuracy_mean": "Accuracy",
                    "precision_mean": "Precision",
                    "recall_mean": "Recall",
                    "f1_mean": "F1-Score",
                    "roc_auc_mean": "ROC-AUC",
                    "average_precision_mean": "Avg. Precision (Mean)",
                    "average_precision_std": "Avg. Precision (Std)",
                }
            )
            st.dataframe(cv_show, width="stretch", hide_index=True)
            st.caption(
                "Note: 5-fold CV scores reflect training-partition model selection (`n = 1,176`); "
                "final generalization performance is measured on the held-out test set (`n = 294`)."
            )

    st.plotly_chart(_plot_model_comparison_bar(comp_df), width="stretch")

    # Confusion Matrix & ROC Curves side by side
    st.markdown(
        '<div class="section-heading">Confusion Matrix & ROC Curves (Held-Out Test)</div>',
        unsafe_allow_html=True,
    )
    col_cm, col_roc = st.columns(2, gap="large")
    with col_cm:
        cm_options = comp_df["model"].tolist()
        default_idx = (
            cm_options.index("LogisticRegression (Optimized Threshold)")
            if "LogisticRegression (Optimized Threshold)" in cm_options
            else 0
        )
        chosen_cm = st.selectbox(
            "Select model configuration for Confusion Matrix",
            options=cm_options,
            index=default_idx,
        )
        cm_row = comp_df[comp_df["model"] == chosen_cm].iloc[0]
        st.plotly_chart(
            _plot_confusion_matrix_heatmap(
                tn=int(cm_row["tn"]),
                fp=int(cm_row["fp"]),
                fn=int(cm_row["fn"]),
                tp=int(cm_row["tp"]),
                title=f"Confusion Matrix — {chosen_cm}",
            ),
            width="stretch",
        )

    with col_roc:
        roc_curves = _compute_frozen_roc_curves(run_id)
        fig_roc = go.Figure()
        for curve in roc_curves:
            is_champ = curve["model"] == meta["selected_algorithm"]
            fig_roc.add_trace(
                go.Scatter(
                    x=curve["fpr"],
                    y=curve["tpr"],
                    mode="lines",
                    name=f"{curve['model']} (AUC={curve['roc_auc']:.3f})",
                    line={"width": 3 if is_champ else 1.6},
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Chance (0.500)",
                line={"dash": "dash", "color": PALETTE["text_muted"], "width": 1.2},
            )
        )
        fig_roc.update_layout(
            title="Held-Out Test ROC Curves Across All Frozen Models",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate (Recall)",
        )
        apply_plotly_theme(fig_roc, height=390)
        st.plotly_chart(fig_roc, width="stretch")

    # Global SHAP Feature Importance
    st.markdown(
        '<div class="section-heading">Global SHAP Feature Importance (Selected Model)</div>',
        unsafe_allow_html=True,
    )
    try:
        global_shap_df = get_cached_global_shap(run_id, top_n=10)
        st.plotly_chart(_plot_global_shap(global_shap_df), width="stretch")
        st.caption(
            "Global SHAP importance indicates which features generally have the greatest influence on "
            "the frozen Logistic Regression model's log-odds output across training records. High importance "
            "reflects predictive influence in the model, not proof that a feature causes employee attrition."
        )
    except Exception as exc:
        st.warning(f"Global SHAP visualization could not be computed: {exc}")

    # Academic & Viva Explanations
    st.markdown(
        '<div class="section-heading">Understanding the Metrics & Model Selection</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        - **Why Logistic Regression was selected:** On a relatively small tabular dataset (`1,176` training rows),
          regularized linear models generalize reliably without memorizing noise. Logistic Regression achieved the
          highest 5-fold CV Average Precision (**`{meta['cv_metrics']['average_precision_mean']:.4f}`**) and also
          led held-out test Average Precision (**`{opt['average_precision']:.4f}`**), demonstrating that a simpler,
          interpretable algorithm can outperform more complex tree and nearest-neighbor ensembles.
        - **Why the 0.37 threshold matters:** Because only 16.12% of employees left, the default `0.50` cutoff missed
          30 of 47 leavers on the test set (`Recall = 36.17%`). Using the training-optimized threshold of **`0.37`**
          lifts Recall to **`46.81%`** (22 of 47 leavers caught) and F1-score from `46.58%` to **`52.38%`**.
        - **Metric Guide:**
          - **Accuracy:** Overall percentage of correct predictions (can look deceptively high on imbalanced data).
          - **Precision:** Among employees predicted to leave, the fraction who actually left.
          - **Recall:** Among all employees who actually left, the fraction the model successfully identified.
          - **F1-score:** Harmonic balance between Precision and Recall.
          - **ROC-AUC:** Ability to rank an actual leaver higher than a retained employee across all cutoffs.
          - **Average Precision (AP):** Summarizes the Precision–Recall trade-off across thresholds; primary ranking metric for imbalanced data.
          - **Confusion Matrix:** Exact counts of True Negatives (`TN`), False Positives (`FP`), False Negatives (`FN`), and True Positives (`TP`).
        """
    )

    with st.expander("Technical Appendix — Hyperparameter Tuning, Calibration & Fairness Reports"):
        hp = reports.get("hyperparameter_results", {})
        if hp and "tuning_results" in hp:
            st.markdown("**Bounded Hyperparameter Tuning Summary (Training CV Only)**")
            hp_rows = [
                {
                    "Algorithm": name,
                    "Search": info["search_method"],
                    "Candidates": info["candidate_configurations"],
                    "Baseline CV AP": info["baseline_cv_ap"],
                    "Tuned CV AP": info["tuned_cv_ap"],
                    "Best Params": str(info["best_params"]),
                }
                for name, info in hp["tuning_results"].items()
            ]
            st.dataframe(pd.DataFrame(hp_rows), width="stretch", hide_index=True)

        cal = meta.get("calibration_summary", {})
        if cal:
            st.markdown(
                f"**Calibration Check:** Uncalibrated Train OOF Brier = `{cal.get('uncalibrated_oof_brier')}`, "
                f"Sigmoid Calibrated OOF Brier = `{cal.get('calibrated_oof_brier')}` → Retained: **{cal.get('calibration_method_final')}**."
            )

        fairness = reports.get("fairness", {})
        if fairness and "groups" in fairness:
            st.markdown("**Demographic Fairness Audit (Held-Out Test; Protected Features Excluded from Inputs)**")
            f_rows = []
            for attr, items in fairness["groups"].items():
                for item in items:
                    f_rows.append(
                        {
                            "Attribute": attr,
                            "Group": item["group"],
                            "n": item["sample_size"],
                            "Actual Positives": item["actual_positives"],
                            "Recall": item["recall"],
                            "FPR": item["false_positive_rate"],
                            "Predicted Positive Rate": item["predicted_positive_rate"],
                        }
                    )
            st.dataframe(pd.DataFrame(f_rows), width="stretch", hide_index=True)

    render_disclaimer()


render_model_comparison_page()
