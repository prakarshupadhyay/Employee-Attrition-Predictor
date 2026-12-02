"""Model evaluation, interpretability, fairness audit, and chart generation.

All final evaluation metrics are computed in a single pass on frozen models
against the untouched held-out test partition. Permutation importance is
computed strictly on a training-only validation split to avoid test leakage.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

import config
from src.preprocessing import (
    get_transformed_feature_names,
    map_transformed_to_original_feature,
)


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    threshold: float = config.DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Compute comprehensive binary classification metrics at a given threshold."""
    y_arr = np.asarray(y_true, dtype=int)
    prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    prec_curve, rec_curve, _ = precision_recall_curve(y_arr, prob_arr)
    # Sort recall ascending for trapezoidal integration; distinct from average_precision
    order = np.argsort(rec_curve)
    trapezoidal_pr_auc = float(auc(rec_curve[order], prec_curve[order]))

    cls_report = classification_report(
        y_arr,
        y_pred,
        target_names=["No (0)", "Yes (1)"],
        output_dict=True,
        zero_division=0,
    )

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_arr, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_arr, y_pred)), 4),
        "precision": round(float(precision_score(y_arr, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_arr, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_arr, y_pred, zero_division=0)), 4),
        "specificity": round(specificity, 4),
        "roc_auc": round(float(roc_auc_score(y_arr, prob_arr)), 4),
        "average_precision": round(float(average_precision_score(y_arr, prob_arr)), 4),
        "trapezoidal_pr_auc": round(trapezoidal_pr_auc, 4),
        "brier_score": round(float(brier_score_loss(y_arr, prob_arr)), 4),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "classification_report": cls_report,
    }


def evaluate_models_on_test(
    fitted_models: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    champion_name: str,
    optimized_threshold: float,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, np.ndarray]]:
    """Evaluate all frozen models once on the held-out test set."""
    test_probs: dict[str, np.ndarray] = {}
    results: dict[str, Any] = {}
    comparison_rows: list[dict[str, Any]] = []

    for model_name, model in fitted_models.items():
        probs = model.predict_proba(X_test)[:, 1]
        test_probs[model_name] = probs

        metrics_default = compute_classification_metrics(
            y_test, probs, threshold=config.DEFAULT_THRESHOLD
        )
        results[model_name] = {"at_default_0_50": metrics_default}

        comparison_rows.append(
            {
                "model": model_name,
                "threshold": config.DEFAULT_THRESHOLD,
                "is_selected_champion": model_name == champion_name,
                "accuracy": metrics_default["accuracy"],
                "balanced_accuracy": metrics_default["balanced_accuracy"],
                "precision": metrics_default["precision"],
                "recall": metrics_default["recall"],
                "f1": metrics_default["f1"],
                "specificity": metrics_default["specificity"],
                "roc_auc": metrics_default["roc_auc"],
                "average_precision": metrics_default["average_precision"],
                "trapezoidal_pr_auc": metrics_default["trapezoidal_pr_auc"],
                "brier_score": metrics_default["brier_score"],
                "tp": metrics_default["tp"],
                "tn": metrics_default["tn"],
                "fp": metrics_default["fp"],
                "fn": metrics_default["fn"],
            }
        )

        if model_name == champion_name:
            metrics_opt = compute_classification_metrics(
                y_test, probs, threshold=optimized_threshold
            )
            results[model_name]["at_optimized_threshold"] = metrics_opt
            comparison_rows.append(
                {
                    "model": f"{model_name} (Optimized Threshold)",
                    "threshold": round(float(optimized_threshold), 4),
                    "is_selected_champion": True,
                    "accuracy": metrics_opt["accuracy"],
                    "balanced_accuracy": metrics_opt["balanced_accuracy"],
                    "precision": metrics_opt["precision"],
                    "recall": metrics_opt["recall"],
                    "f1": metrics_opt["f1"],
                    "specificity": metrics_opt["specificity"],
                    "roc_auc": metrics_opt["roc_auc"],
                    "average_precision": metrics_opt["average_precision"],
                    "trapezoidal_pr_auc": metrics_opt["trapezoidal_pr_auc"],
                    "brier_score": metrics_opt["brier_score"],
                    "tp": metrics_opt["tp"],
                    "tn": metrics_opt["tn"],
                    "fp": metrics_opt["fp"],
                    "fn": metrics_opt["fn"],
                }
            )

    comparison_df = pd.DataFrame(comparison_rows)
    return results, comparison_df, test_probs


def compute_feature_importance_summary(
    fitted_models: dict[str, Any],
    champion_uncalibrated_pipeline: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> pd.DataFrame:
    """Extract global feature importances and training-validation permutation importance.

    Note:
        Permutation importance is computed on an internal 80/20 stratified
        validation split of ``X_train, y_train`` so the held-out test set is
        never accessed for feature interpretation.
    """
    original_cols = list(X_train.columns)
    records: list[dict[str, Any]] = []

    # 1. Logistic Regression coefficients (from fitted LR pipeline if available)
    lr_pipe = fitted_models.get("LogisticRegression")
    if lr_pipe is not None and hasattr(lr_pipe, "named_steps"):
        pre = lr_pipe.named_steps["preprocessor"]
        clf = lr_pipe.named_steps["classifier"]
        t_names = get_transformed_feature_names(pre)
        coefs = clf.coef_.ravel()
        for t_name, coef in zip(t_names, coefs):
            orig = map_transformed_to_original_feature(t_name, original_cols)
            records.append(
                {
                    "model": "LogisticRegression",
                    "method": "Standardized Coefficient",
                    "transformed_feature": t_name,
                    "original_feature": orig,
                    "importance_value": round(float(abs(coef)), 6),
                    "signed_value": round(float(coef), 6),
                }
            )

    # 2. Tree-based impurity importances (RandomForest & GradientBoosting)
    for tree_name in ("RandomForest", "GradientBoosting"):
        pipe = fitted_models.get(tree_name)
        if pipe is not None and hasattr(pipe, "named_steps"):
            pre = pipe.named_steps["preprocessor"]
            clf = pipe.named_steps["classifier"]
            t_names = get_transformed_feature_names(pre)
            for t_name, imp in zip(t_names, clf.feature_importances_):
                orig = map_transformed_to_original_feature(t_name, original_cols)
                records.append(
                    {
                        "model": tree_name,
                        "method": "Impurity Importance (Gini/Friedman)",
                        "transformed_feature": t_name,
                        "original_feature": orig,
                        "importance_value": round(float(imp), 6),
                        "signed_value": round(float(imp), 6),
                    }
                )

    # 3. Training-validation permutation importance on champion architecture
    X_sub_tr, X_sub_val, y_sub_tr, y_sub_val = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=config.RANDOM_STATE,
        stratify=y_train,
    )
    val_model = clone(champion_uncalibrated_pipeline)
    val_model.fit(X_sub_tr, y_sub_tr)
    perm = permutation_importance(
        val_model,
        X_sub_val,
        y_sub_val,
        scoring="average_precision",
        n_repeats=10,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    for col, mean_imp, std_imp in zip(
        original_cols, perm.importances_mean, perm.importances_std
    ):
        records.append(
            {
                "model": "Champion (Train-Val Split)",
                "method": "Permutation Importance (AP drop)",
                "transformed_feature": col,
                "original_feature": col,
                "importance_value": round(float(mean_imp), 6),
                "signed_value": round(float(std_imp), 6),
            }
        )

    return pd.DataFrame(records)


def compute_fairness_analysis(
    champion_model: Any,
    test_df: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float,
) -> dict[str, Any]:
    """Audit held-out predictions across demographic attributes not used as inputs."""
    probs = champion_model.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)
    y_arr = y_test.to_numpy(dtype=int)

    eval_df = test_df[["Gender", "MaritalStatus", "Age"]].copy()
    eval_df["AgeGroup"] = pd.cut(
        eval_df["Age"],
        bins=[17, 29, 45, 100],
        labels=["18-29", "30-45", "46+"],
    ).astype(str)
    eval_df["y_true"] = y_arr
    eval_df["y_pred"] = preds

    group_results: dict[str, list[dict[str, Any]]] = {}
    for attr in ("Gender", "MaritalStatus", "AgeGroup"):
        rows: list[dict[str, Any]] = []
        for group_val, sub in eval_df.groupby(attr, observed=False):
            n = int(len(sub))
            positives = int((sub["y_true"] == 1).sum())
            negatives = int((sub["y_true"] == 0).sum())
            tp = int(((sub["y_true"] == 1) & (sub["y_pred"] == 1)).sum())
            fp = int(((sub["y_true"] == 0) & (sub["y_pred"] == 1)).sum())
            pred_pos = int((sub["y_pred"] == 1).sum())

            recall_val = round(tp / positives, 4) if positives > 0 else None
            fpr_val = round(fp / negatives, 4) if negatives > 0 else None
            ppr_val = round(pred_pos / n, 4) if n > 0 else None

            rows.append(
                {
                    "group": str(group_val),
                    "sample_size": n,
                    "actual_positives": positives,
                    "predicted_positives": pred_pos,
                    "recall": recall_val,
                    "false_positive_rate": fpr_val,
                    "predicted_positive_rate": ppr_val,
                    "small_sample_warning": n < 30,
                }
            )
        group_results[attr] = rows

    return {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "decision_threshold": round(float(threshold), 4),
        "sensitive_attributes_excluded_from_model": list(
            config.SENSITIVE_DEMOGRAPHIC_COLUMNS
        ),
        "groups": group_results,
        "limitations": [
            "Subgroups with small held-out sample sizes (n < 30) have high estimation uncertainty and must not be interpreted as conclusive.",
            "Excluding sensitive attributes from model inputs does not automatically eliminate disparities because correlated proxy features remain.",
            "This audit is strictly for academic error-analysis and does not verify legal compliance or production fairness.",
        ],
    }


def generate_model_figures(
    cv_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    test_probs: dict[str, np.ndarray],
    y_test: pd.Series,
    champion_name: str,
    optimized_threshold: float,
    oof_raw_probs: np.ndarray,
    oof_cal_probs: np.ndarray | None,
    y_train: pd.Series,
    threshold_df: pd.DataFrame,
    importance_df: pd.DataFrame,
    figures_dir: Path = config.MODEL_FIGURES_DIR,
) -> list[str]:
    """Generate and save Phase 2 model evaluation and diagnostic plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved: list[str] = []

    # 1. CV vs Held-out Test Model Comparison (AP & ROC-AUC)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    cv_plot = cv_df[cv_df["stage"] == "Tuned CV (5-Fold)"].copy()
    if cv_plot.empty:
        cv_plot = cv_df.copy()

    test_base = comparison_df[
        ~comparison_df["model"].str.contains("Optimized Threshold")
    ].copy()

    merged = pd.merge(
        cv_plot[["model", "average_precision_mean", "roc_auc_mean"]],
        test_base[["model", "average_precision", "roc_auc"]],
        on="model",
        how="inner",
    )
    x = np.arange(len(merged))
    w = 0.36
    axes[0].bar(x - w / 2, merged["average_precision_mean"], w, label="Train 5-Fold CV", color="#6366F1")
    axes[0].bar(x + w / 2, merged["average_precision"], w, label="Held-Out Test", color="#14B8A6")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(merged["model"], rotation=25, ha="right")
    axes[0].set_title("Average Precision: Training CV vs. Held-Out Test")
    axes[0].set_ylim(0, 1.0)
    axes[0].legend()

    axes[1].bar(x - w / 2, merged["roc_auc_mean"], w, label="Train 5-Fold CV", color="#6366F1")
    axes[1].bar(x + w / 2, merged["roc_auc"], w, label="Held-Out Test", color="#14B8A6")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(merged["model"], rotation=25, ha="right")
    axes[1].set_title("ROC-AUC: Training CV vs. Held-Out Test")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()

    fig.tight_layout()
    p1 = figures_dir / "01_cv_vs_test_model_comparison.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1.name)

    # 2. ROC Curves (Held-Out Test)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for name, probs in test_probs.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        score = roc_auc_score(y_test, probs)
        lw = 2.6 if name == champion_name else 1.5
        ax.plot(fpr, tpr, linewidth=lw, label=f"{name} (AUC = {score:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Chance (0.500)")
    ax.set_title("Held-Out Test ROC Curves")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    p2 = figures_dir / "02_roc_curves.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2.name)

    # 3. Precision-Recall Curves (Held-Out Test)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    baseline_rate = float(np.mean(y_test))
    for name, probs in test_probs.items():
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap = average_precision_score(y_test, probs)
        lw = 2.6 if name == champion_name else 1.5
        ax.plot(rec, prec, linewidth=lw, label=f"{name} (AP = {ap:.3f})")
    ax.axhline(
        baseline_rate,
        color="gray",
        linestyle="--",
        label=f"Positive Prevalence ({baseline_rate:.3f})",
    )
    ax.set_title("Held-Out Test Precision-Recall Curves")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    p3 = figures_dir / "03_precision_recall_curves.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3.name)

    # 4. Confusion Matrices (Champion Default 0.50 vs Optimized Threshold + Top Models)
    cm_panels = []
    champ_probs = test_probs[champion_name]
    cm_panels.append(
        (
            f"{champion_name}\n(Default Threshold = 0.50)",
            confusion_matrix(y_test, (champ_probs >= 0.50).astype(int), labels=[0, 1]),
        )
    )
    cm_panels.append(
        (
            f"{champion_name}\n(Optimized Threshold = {optimized_threshold:.2f})",
            confusion_matrix(
                y_test, (champ_probs >= optimized_threshold).astype(int), labels=[0, 1]
            ),
        )
    )
    for other in ("LogisticRegression", "RandomForest", "GradientBoosting"):
        if other != champion_name and other in test_probs:
            cm_panels.append(
                (
                    f"{other}\n(Threshold = 0.50)",
                    confusion_matrix(
                        y_test, (test_probs[other] >= 0.50).astype(int), labels=[0, 1]
                    ),
                )
            )

    n_panels = len(cm_panels)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.2 * n_panels, 4.0))
    if n_panels == 1:
        axes = [axes]
    for ax, (title, cm) in zip(axes, cm_panels):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred No", "Pred Yes"],
            yticklabels=["Actual No", "Actual Yes"],
            ax=ax,
        )
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    p4 = figures_dir / "04_confusion_matrices.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4.name)

    # 5. Calibration Curve & Predicted Probability Distribution (Training OOF)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    prob_true_raw, prob_pred_raw = calibration_curve(
        y_train, oof_raw_probs, n_bins=8, strategy="quantile"
    )
    brier_raw = brier_score_loss(y_train, oof_raw_probs)
    axes[0].plot(
        prob_pred_raw,
        prob_true_raw,
        marker="o",
        color="#6366F1",
        label=f"Uncalibrated OOF (Brier={brier_raw:.4f})",
    )
    if oof_cal_probs is not None:
        prob_true_cal, prob_pred_cal = calibration_curve(
            y_train, oof_cal_probs, n_bins=8, strategy="quantile"
        )
        brier_cal = brier_score_loss(y_train, oof_cal_probs)
        axes[0].plot(
            prob_pred_cal,
            prob_true_cal,
            marker="s",
            color="#14B8A6",
            label=f"Sigmoid Calibrated OOF (Brier={brier_cal:.4f})",
        )
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect Calibration")
    axes[0].set_title(f"{champion_name} Training OOF Calibration Curve")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Observed Attrition Fraction")
    axes[0].legend()

    dist_probs = oof_cal_probs if oof_cal_probs is not None else oof_raw_probs
    sns.histplot(
        dist_probs[y_train == 0],
        bins=20,
        color="#4F46E5",
        alpha=0.55,
        label="Retained (0)",
        ax=axes[1],
    )
    sns.histplot(
        dist_probs[y_train == 1],
        bins=20,
        color="#E11D48",
        alpha=0.65,
        label="Attrited (1)",
        ax=axes[1],
    )
    axes[1].axvline(
        optimized_threshold,
        color="#0F172A",
        linestyle="--",
        linewidth=1.8,
        label=f"Selected Threshold = {optimized_threshold:.2f}",
    )
    axes[1].set_title("Training OOF Predicted Probability Distribution")
    axes[1].set_xlabel("Estimated Attrition Probability")
    axes[1].legend()

    fig.tight_layout()
    p5 = figures_dir / "05_calibration_curve_and_prob_dist.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(p5.name)

    # 6. Threshold Optimization Curve (Training OOF)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(threshold_df["threshold"], threshold_df["precision"], label="Precision", color="#3B82F6")
    ax.plot(threshold_df["threshold"], threshold_df["recall"], label="Recall", color="#E11D48")
    ax.plot(threshold_df["threshold"], threshold_df["f1"], label="F1-Score", color="#10B981", linewidth=2.2)
    ax.axvline(0.50, color="gray", linestyle=":", label="Default (0.50)")
    ax.axvline(
        optimized_threshold,
        color="#4F46E5",
        linestyle="--",
        linewidth=2.0,
        label=f"Selected ({optimized_threshold:.2f})",
    )
    ax.set_title(f"{champion_name} — Precision, Recall & F1 vs. Decision Threshold (Train OOF)")
    ax.set_xlabel("Classification Threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.02)
    ax.legend()
    fig.tight_layout()
    p6 = figures_dir / "06_threshold_tradeoff.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(p6.name)

    # 7. Top 15 Permutation Importances (Training Validation Split)
    perm_df = (
        importance_df[importance_df["method"] == "Permutation Importance (AP drop)"]
        .sort_values("importance_value", ascending=False)
        .head(15)
        .sort_values("importance_value", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.barh(
        perm_df["original_feature"],
        perm_df["importance_value"],
        xerr=perm_df["signed_value"],
        color="#6366F1",
        alpha=0.9,
    )
    ax.axvline(0.0, color="#0F172A", linewidth=0.8)
    ax.set_title("Top 15 Features by Permutation Importance (Train-Val Split, AP Drop)")
    ax.set_xlabel("Mean Decrease in Average Precision (± Std)")
    fig.tight_layout()
    p7 = figures_dir / "07_feature_importance_top15.png"
    fig.savefig(p7, dpi=150)
    plt.close(fig)
    saved.append(p7.name)

    return saved


def save_evaluation_reports(
    test_results: dict[str, Any],
    comparison_df: pd.DataFrame,
    importance_df: pd.DataFrame,
    fairness_report: dict[str, Any],
    champion_name: str,
    optimized_threshold: float,
    saved_figures: list[str],
    dataset_sha256: str,
    run_id: str,
) -> None:
    """Persist structured CSV/JSON evaluation outputs and Markdown evaluation summary."""
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(config.MODEL_COMPARISON_CSV_PATH, index=False)
    importance_df.to_csv(config.FEATURE_IMPORTANCE_CSV_PATH, index=False)
    config.FAIRNESS_ANALYSIS_JSON_PATH.write_text(
        json.dumps(fairness_report, indent=2), encoding="utf-8"
    )

    test_payload = {
        "run_id": run_id,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": dataset_sha256,
        "selected_champion_from_cv": champion_name,
        "optimized_threshold": round(float(optimized_threshold), 4),
        "models": test_results,
    }
    config.TEST_METRICS_JSON_PATH.write_text(
        json.dumps(test_payload, indent=2), encoding="utf-8"
    )

    # Render Markdown Evaluation Report
    champ_def = test_results[champion_name]["at_default_0_50"]
    champ_opt = test_results[champion_name]["at_optimized_threshold"]

    # Check transparently if another candidate achieved higher test AP
    non_dummy = comparison_df[
        (~comparison_df["model"].isin(["DummyClassifier"]))
        & (~comparison_df["model"].str.contains("Optimized Threshold"))
    ]
    top_test_ap_row = non_dummy.sort_values("average_precision", ascending=False).iloc[0]

    lines = [
        "# Model Evaluation Report — AttritionAI (Project ID: 104)",
        "",
        f"- **Run ID:** `{run_id}`",
        f"- **Dataset SHA-256:** `{dataset_sha256}`",
        f"- **Selected Champion (chosen strictly via 5-fold Training CV Average Precision):** `{champion_name}`",
        f"- **Optimized Threshold (from Training OOF):** `{optimized_threshold:.2f}`",
        "",
        "## 1. Held-Out Test Set Comparison (n = 294, Evaluated Once)",
        "",
        "| Model | Threshold | Accuracy | Bal. Acc | Precision | Recall | F1 | Specificity | ROC-AUC | Avg. Precision | Trap. PR-AUC | Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in comparison_df.iterrows():
        lines.append(
            f"| {r['model']} | {r['threshold']:.2f} | {r['accuracy']:.4f} | "
            f"{r['balanced_accuracy']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | "
            f"{r['f1']:.4f} | {r['specificity']:.4f} | {r['roc_auc']:.4f} | "
            f"{r['average_precision']:.4f} | {r['trapezoidal_pr_auc']:.4f} | {r['brier_score']:.4f} |"
        )

    lines.extend(
        [
            "",
            f"> **Metric Transparency:** On the held-out test set, `{top_test_ap_row['model']}` achieved "
            f"Average Precision = `{top_test_ap_row['average_precision']:.4f}` compared to training-selected "
            f"champion `{champion_name}` (`{champ_def['average_precision']:.4f}`). Per strict anti-leakage policy, "
            "the training-CV champion is retained without post-hoc test-set model switching.",
            "",
            f"## 2. Champion Confusion Matrix Breakdown (`{champion_name}`)",
            "",
            f"- **At Default Threshold (0.50):** TP={champ_def['tp']}, FP={champ_def['fp']}, "
            f"TN={champ_def['tn']}, FN={champ_def['fn']} (Recall={champ_def['recall']:.4f}, "
            f"Precision={champ_def['precision']:.4f}, F1={champ_def['f1']:.4f})",
            f"- **At Optimized Threshold ({optimized_threshold:.2f}):** TP={champ_opt['tp']}, FP={champ_opt['fp']}, "
            f"TN={champ_opt['tn']}, FN={champ_opt['fn']} (Recall={champ_opt['recall']:.4f}, "
            f"Precision={champ_opt['precision']:.4f}, F1={champ_opt['f1']:.4f})",
            "",
            "## 3. Preliminary Feature Importance (Top 10 by Train-Val Permutation Importance)",
            "",
            "| Original Feature | Mean AP Drop | Std |",
            "|---|---:|---:|",
        ]
    )

    perm_top = (
        importance_df[importance_df["method"] == "Permutation Importance (AP drop)"]
        .sort_values("importance_value", ascending=False)
        .head(10)
    )
    for _, row in perm_top.iterrows():
        lines.append(
            f"| `{row['original_feature']}` | {row['importance_value']:.5f} | {row['signed_value']:.5f} |"
        )

    lines.extend(
        [
            "",
            "> **Note on Impurity Importance:** Gini/Friedman impurity importances (saved alongside standardized Logistic Regression coefficients in `reports/feature_importance.csv`) are biased toward high-cardinality or continuous features and reflect training split behavior rather than causal impact.",
            "",
            "## 4. Demographic Fairness Audit (Held-Out Test Set, Protected Features Excluded from Inputs)",
            "",
            "| Attribute | Group | n | Actual Positives | Recall | FPR | Predicted Positive Rate | Small Sample (<30) |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for attr, rows in fairness_report["groups"].items():
        for row in rows:
            rec_s = f"{row['recall']:.4f}" if row["recall"] is not None else "N/A"
            fpr_s = f"{row['false_positive_rate']:.4f}" if row["false_positive_rate"] is not None else "N/A"
            ppr_s = f"{row['predicted_positive_rate']:.4f}" if row["predicted_positive_rate"] is not None else "N/A"
            lines.append(
                f"| `{attr}` | {row['group']} | {row['sample_size']} | {row['actual_positives']} | "
                f"{rec_s} | {fpr_s} | {ppr_s} | {'Yes' if row['small_sample_warning'] else 'No'} |"
            )

    lines.extend(["", "## 5. Saved Model Evaluation Figures", ""])
    for fname in saved_figures:
        lines.append(f"- `reports/figures/models/{fname}`")

    config.MODEL_EVALUATION_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
