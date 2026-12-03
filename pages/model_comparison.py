"""Page 3 — Model Comparison, Evaluation & Most Important Features."""

from __future__ import annotations

import json

import joblib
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


def _readable_model_label(raw_name: str, is_final_threshold: bool = False) -> str:
    """Convert internal classifier names to clean, readable display labels."""
    if raw_name == "LogisticRegression (Optimized Threshold)" or is_final_threshold:
        return "Logistic Regression (Final Threshold 0.37)"
    if raw_name == "LogisticRegression":
        return "Logistic Regression (Default 0.50)"
    return format_algorithm_name(raw_name)


@st.cache_data(show_spinner=False)
def _compute_frozen_roc_curves(run_id: str) -> list[dict]:
    """Compute ROC curve coordinates from saved candidate models on test data."""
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
                "display_name": format_algorithm_name(model_name),
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "roc_auc": auc_val,
            }
        )
    return curves


def _plot_model_comparison_bar(comp_df: pd.DataFrame) -> go.Figure:
    base_rows = comp_df[~comp_df["model"].str.contains("Optimized Threshold")].copy()
    base_rows["display_name"] = base_rows["model"].map(format_algorithm_name)
    fig = go.Figure(
        data=[
            go.Bar(
                name="Average Precision",
                x=base_rows["display_name"],
                y=base_rows["average_precision"],
                marker_color=PALETTE["indigo"],
                text=[f"{v:.3f}" for v in base_rows["average_precision"]],
                textposition="outside",
                cliponaxis=False,
            ),
            go.Bar(
                name="ROC-AUC",
                x=base_rows["display_name"],
                y=base_rows["roc_auc"],
                marker_color=PALETTE["retained"],
                text=[f"{v:.3f}" for v in base_rows["roc_auc"]],
                textposition="outside",
                cliponaxis=False,
            ),
            go.Bar(
                name="F1-Score (thr=0.50)",
                x=base_rows["display_name"],
                y=base_rows["f1"],
                marker_color=PALETTE["warning"],
                text=[f"{v:.3f}" for v in base_rows["f1"]],
                textposition="outside",
                cliponaxis=False,
            ),
        ]
    )
    fig.update_layout(
        barmode="group",
        title="Model Comparison (Test Data, n=294)",
        yaxis_title="Score",
        yaxis_range=[0, 1.12],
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
            x=["Predicted: Stay (No)", "Predicted: Leave (Yes)"],
            y=["Actual: Stay (No)", "Actual: Leave (Yes)"],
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
                cliponaxis=False,
                textfont={"color": PALETTE["text_primary"], "size": 11},
                hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f} log-odds<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title="Most Important Features — Global SHAP (Training Data)",
        xaxis_title="Average Impact Magnitude (SHAP Log-Odds)",
        xaxis_range=[0, ordered["mean_abs_shap_logit"].max() * 1.24],
    )
    return apply_plotly_theme(fig, height=390)


def render_model_comparison_page() -> None:
    """Render simplified Model Comparison, Confusion Matrix, ROC & Global SHAP."""
    render_page_header(
        kicker="Model Evaluation · 6 Classifiers",
        title="Model Comparison",
        subtitle=(
            "Compare six classification algorithms using 5-fold cross-validation and the "
            "294-employee test dataset."
        ),
    )

    artifacts, model_err = try_load_model_artifacts()
    reports = load_saved_reports()
    _, _, _, _ = try_load_dataset()

    if model_err or artifacts is None or "comparison_df" not in reports:
        st.error(
            "Model comparison results are unavailable. "
            "Run `python -m src.train` from the terminal to generate trained models."
        )
        return

    meta = artifacts.metadata
    comp_df: pd.DataFrame = reports["comparison_df"].copy()
    cv_df: pd.DataFrame | None = reports.get("cv_df")
    opt = meta["held_out_test_metrics"]["at_optimized_threshold"]
    def_m = meta["held_out_test_metrics"]["at_default_0_50"]
    run_id = str(meta["run_id"])

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Selected Model", format_algorithm_name(str(meta["selected_algorithm"])), "Best CV average precision")
    with c2:
        render_kpi_card("CV Avg. Precision", f"{meta['cv_metrics']['average_precision_mean']:.4f}", "Training 5-fold CV")
    with c3:
        render_kpi_card("Test Avg. Precision", f"{opt['average_precision']:.4f}", f"Test ROC-AUC: {opt['roc_auc']:.4f}", accent="retained")
    with c4:
        render_kpi_card("Test Accuracy", f"{opt['accuracy']*100:.2f}%", f"Test F1-score: {opt['f1']*100:.2f}%", accent="retained")
    with c5:
        render_kpi_card("Threshold", f"{meta['classification_threshold']:.2f}", f"vs default 0.50 (F1 {def_m['f1']*100:.2f}%)")

    st.info(
        "**Why Dummy Classifier is included:** `Dummy Classifier` is a simple baseline that always predicts "
        "\"No\" (stay). It reaches 84.01% test accuracy because 83.88% of employees stayed, yet it catches "
        "**0% of employees who left**. This shows why accuracy alone is not enough for imbalanced data."
    )

    tab_test, tab_cv = st.tabs(
        ["Test Data Results (294 employees)", "Cross-Validation Results (1,176 training employees)"]
    )

    with tab_test:
        # Mark ONLY the deployed threshold=0.37 configuration as Final Model
        comp_df["display_model"] = [
            _readable_model_label(str(r["model"]), is_final_threshold=("Optimized Threshold" in str(r["model"])))
            for _, r in comp_df.iterrows()
        ]
        comp_df["is_final_deployed"] = [
            "Optimized Threshold" in str(r["model"]) for _, r in comp_df.iterrows()
        ]

        display_test = comp_df[
            [
                "display_model",
                "threshold",
                "is_final_deployed",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "average_precision",
            ]
        ].rename(
            columns={
                "display_model": "Model",
                "threshold": "Threshold",
                "is_final_deployed": "Final Model",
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
        st.caption(
            "Logistic Regression is the selected algorithm. Its default 0.50 threshold row is shown for comparison, "
            "and the final prediction app uses threshold 0.37."
        )

    with tab_cv:
        if cv_df is not None:
            tuned_cv = cv_df[cv_df["stage"] == "Tuned CV (5-Fold)"].copy()
            dummy_cv = cv_df[cv_df["model"] == "DummyClassifier"].copy()
            cv_show = pd.concat([dummy_cv, tuned_cv], ignore_index=True)
            cv_show["display_model"] = cv_show["model"].map(format_algorithm_name)
            cv_table = cv_show[
                [
                    "display_model",
                    "accuracy_mean",
                    "precision_mean",
                    "recall_mean",
                    "f1_mean",
                    "roc_auc_mean",
                    "average_precision_mean",
                ]
            ].rename(
                columns={
                    "display_model": "Model",
                    "accuracy_mean": "Accuracy",
                    "precision_mean": "Precision",
                    "recall_mean": "Recall",
                    "f1_mean": "F1-Score",
                    "roc_auc_mean": "ROC-AUC",
                    "average_precision_mean": "Avg. Precision",
                }
            )
            st.dataframe(cv_table, width="stretch", hide_index=True)
            st.caption(
                "5-fold cross-validation scores were measured on the 1,176-employee training data before evaluating on test data."
            )

    st.plotly_chart(_plot_model_comparison_bar(comp_df), width="stretch")

    st.markdown(
        '<div class="section-heading">Confusion Matrix & ROC Curves (Test Data)</div>',
        unsafe_allow_html=True,
    )
    col_cm, col_roc = st.columns(2, gap="large")
    with col_cm:
        cm_labels = comp_df["display_model"].tolist()
        default_idx = (
            cm_labels.index("Logistic Regression (Final Threshold 0.37)")
            if "Logistic Regression (Final Threshold 0.37)" in cm_labels
            else 0
        )
        chosen_cm = st.selectbox(
            "Choose a model to view its Confusion Matrix",
            options=cm_labels,
            index=default_idx,
        )
        cm_row = comp_df[comp_df["display_model"] == chosen_cm].iloc[0]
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
                    name=f"{curve['display_name']} (AUC={curve['roc_auc']:.3f})",
                    line={"width": 3 if is_champ else 1.6},
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Guessing (0.500)",
                line={"dash": "dash", "color": PALETTE["text_muted"], "width": 1.2},
            )
        )
        fig_roc.update_layout(
            title="ROC Curves (Test Data, n=294)",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate (Recall)",
        )
        apply_plotly_theme(fig_roc, height=390)
        st.plotly_chart(fig_roc, width="stretch")

    st.markdown(
        '<div class="section-heading">Most Important Features (Global SHAP)</div>',
        unsafe_allow_html=True,
    )
    try:
        global_shap_df = get_cached_global_shap(run_id, top_n=10)
        st.plotly_chart(_plot_global_shap(global_shap_df), width="stretch")
        st.caption(
            "Global SHAP importance shows which features generally had the largest influence on the "
            "Logistic Regression model's output across training records. High importance does not prove causation."
        )
    except Exception as exc:
        st.warning(f"Global SHAP chart could not be computed: {exc}")

    st.markdown(
        '<div class="section-heading">Simple Guide to Model Selection & Metrics</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        - **Why Logistic Regression was selected:** We compared the models using cross-validation. Logistic Regression
          was selected because it achieved the best average precision (**`{meta['cv_metrics']['average_precision_mean']:.4f}`**
          in cross-validation and **`{opt['average_precision']:.4f}`** on the test data), which is useful when one class
          is much smaller than the other. A simpler model can outperform complex tree models on smaller datasets.
        - **Why we use threshold `0.37`:** By default, classifiers predict "Yes" above `0.50` probability. Lowering the
          cutoff to **`0.37`** (selected on training data) improved Recall on the test data from `36.17%` to **`46.81%`**
          (catching **22 of 47** actual leavers instead of 17).
        - **Key Metrics Explained:**
          - **Accuracy:** Percentage of all employees classified correctly.
          - **Precision:** Out of employees predicted to leave, how many actually left.
          - **Recall:** Out of all employees who actually left, how many the model caught.
          - **F1-Score:** Combined balance of Precision and Recall.
          - **ROC-AUC:** How well the model separates employees who stayed from those who left across cutoffs.
          - **Average Precision:** Overall Precision–Recall summary focused on the minority (`Yes`) class.
          - **Confusion Matrix:** Exact table of True Negatives (`TN`), False Positives (`FP`), False Negatives (`FN`), and True Positives (`TP`).
        """
    )

    with st.expander("Technical Details — Tuning, Calibration, Class Weighting & Fairness"):
        hp = reports.get("hyperparameter_results", {})
        if hp and "tuning_results" in hp:
            st.markdown("**Hyperparameter Tuning (Training Cross-Validation)**")
            hp_rows = [
                {
                    "Algorithm": format_algorithm_name(name),
                    "Search": info["search_method"],
                    "Candidates": info["candidate_configurations"],
                    "Baseline CV AP": info["baseline_cv_ap"],
                    "Tuned CV AP": info["tuned_cv_ap"],
                    "Best Parameters": str(info["best_params"]),
                }
                for name, info in hp["tuning_results"].items()
            ]
            st.dataframe(pd.DataFrame(hp_rows), width="stretch", hide_index=True)

        cal = meta.get("calibration_summary", {})
        if cal:
            st.markdown(
                f"**Probability Calibration Check:** Uncalibrated training Brier score = `{cal.get('uncalibrated_oof_brier')}`, "
                f"Sigmoid calibrated Brier score = `{cal.get('calibrated_oof_brier')}` → Retained: **{cal.get('calibration_method_final')}**."
            )

        fairness = reports.get("fairness", {})
        if fairness and "groups" in fairness:
            st.markdown("**Demographic Fairness Check (Test Data; Sensitive Columns Excluded from Inputs)**")
            f_rows = []
            for attr, items in fairness["groups"].items():
                for item in items:
                    f_rows.append(
                        {
                            "Attribute": attr,
                            "Group": item["group"],
                            "n": item["sample_size"],
                            "Actual Left": item["actual_positives"],
                            "Recall": item["recall"],
                            "False Positive Rate": item["false_positive_rate"],
                            "Predicted Leave Rate": item["predicted_positive_rate"],
                        }
                    )
            st.dataframe(pd.DataFrame(f_rows), width="stretch", hide_index=True)

    render_disclaimer()


render_model_comparison_page()
