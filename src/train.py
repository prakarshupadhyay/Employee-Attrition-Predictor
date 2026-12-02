"""End-to-end leakage-free ML training pipeline for AttritionAI (Project ID: 104).

Run explicitly via:
    python -m src.train

Workflow:
    1. Load raw CSV and verify SHA-256 integrity.
    2. Perform stratified 80/20 train-test split (random_state=42).
    3. Conduct training-only CV experiments for feature engineering & class weighting.
    4. Run 5-fold StratifiedKFold baseline CV across all 6 classifiers.
    5. Run bounded hyperparameter tuning (scoring='average_precision') on the 5
       genuine classifiers and select the champion strictly via training CV AP.
    6. Assess probability calibration (sigmoid) and optimize the classification
       threshold using training-only out-of-fold probabilities.
    7. Fit frozen models on full training partition and run single-pass evaluation
       on the held-out test set.
    8. Persist Joblib pipelines and JSON/CSV/Markdown artifacts, then verify
       reloaded predictions match pre-serialization predictions.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import plotly
import seaborn
import shap
import sklearn
import streamlit
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

import config
from src.data_loader import load_dataset_with_metadata
from src.evaluate import (
    compute_fairness_analysis,
    compute_feature_importance_summary,
    evaluate_models_on_test,
    generate_model_figures,
    save_evaluation_reports,
)
from src.feature_engineering import ENGINEERED_FEATURE_DEFINITIONS
from src.preprocessing import (
    build_preprocessor,
    classify_modeling_columns,
    create_stratified_split,
    get_feature_exclusion_policy,
    get_transformed_feature_names,
    save_split_manifest,
    split_features_and_target,
)

CV_SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
}


def build_base_model_pipelines(
    X_sample: pd.DataFrame,
    include_engineered: bool = False,
) -> dict[str, Pipeline]:
    """Construct the 6 baseline pipelines (1 Dummy + 5 genuine classifiers)."""
    rs = config.RANDOM_STATE
    return {
        "DummyClassifier": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X_sample, scale_numeric=False, include_engineered=include_engineered)),
                ("classifier", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "LogisticRegression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X_sample, scale_numeric=True, include_engineered=include_engineered)),
                ("classifier", LogisticRegression(max_iter=1000, random_state=rs)),
            ]
        ),
        "DecisionTree": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X_sample, scale_numeric=False, include_engineered=include_engineered)),
                ("classifier", DecisionTreeClassifier(random_state=rs)),
            ]
        ),
        "RandomForest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X_sample, scale_numeric=False, include_engineered=include_engineered)),
                ("classifier", RandomForestClassifier(n_estimators=200, random_state=rs, n_jobs=-1)),
            ]
        ),
        "GradientBoosting": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X_sample, scale_numeric=False, include_engineered=include_engineered)),
                ("classifier", GradientBoostingClassifier(random_state=rs)),
            ]
        ),
        "KNeighbors": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X_sample, scale_numeric=True, include_engineered=include_engineered)),
                ("classifier", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
    }


def _summarize_cv(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
    model_name: str,
    stage: str,
) -> dict[str, Any]:
    """Run cross_validate and compute mean/std across all 7 CV metrics."""
    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=CV_SCORING,
        n_jobs=-1,
        error_score="raise",
    )
    row: dict[str, Any] = {"model": model_name, "stage": stage}
    for metric in CV_SCORING:
        vals = scores[f"test_{metric}"]
        row[f"{metric}_mean"] = round(float(np.mean(vals)), 4)
        row[f"{metric}_std"] = round(float(np.std(vals)), 4)
    return row


def run_feature_engineering_experiment(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> dict[str, Any]:
    """Compare original 27 predictors vs. original + 4 engineered ratios on train CV."""
    results: dict[str, Any] = {}
    deltas: list[float] = []

    for model_name in ("LogisticRegression", "RandomForest"):
        base_pipe = build_base_model_pipelines(X_train, include_engineered=False)[model_name]
        eng_pipe = build_base_model_pipelines(X_train, include_engineered=True)[model_name]

        base_cv = _summarize_cv(base_pipe, X_train, y_train, cv, model_name, "Original")
        eng_cv = _summarize_cv(eng_pipe, X_train, y_train, cv, model_name, "Engineered")
        delta_ap = round(eng_cv["average_precision_mean"] - base_cv["average_precision_mean"], 4)
        deltas.append(delta_ap)

        results[model_name] = {
            "original_ap": base_cv["average_precision_mean"],
            "engineered_ap": eng_cv["average_precision_mean"],
            "original_roc_auc": base_cv["roc_auc_mean"],
            "engineered_roc_auc": eng_cv["roc_auc_mean"],
            "ap_delta": delta_ap,
        }

    mean_delta = round(float(np.mean(deltas)), 4)
    # Retain engineered features only if average CV AP improves measurably (> +0.002)
    retained = mean_delta > 0.002
    return {
        "candidate_features": ENGINEERED_FEATURE_DEFINITIONS,
        "comparisons": results,
        "mean_ap_delta": mean_delta,
        "retained": retained,
        "decision_rationale": (
            f"Retained engineered ratio features (mean CV AP delta = {mean_delta:+.4f})."
            if retained
            else f"Did not retain engineered ratio features in active pipeline (mean CV AP delta = {mean_delta:+.4f} <= +0.002 threshold); keeping simpler 27-feature set."
        ),
    }


def run_imbalance_strategy_experiment(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
    include_engineered: bool,
) -> dict[str, Any]:
    """Compare unweighted vs. class/sample-weighted training inside 5-fold CV."""
    strategies: dict[str, Any] = {}
    pipes = build_base_model_pipelines(X_train, include_engineered=include_engineered)

    for model_name in ("LogisticRegression", "DecisionTree", "RandomForest"):
        unweighted = _summarize_cv(
            clone(pipes[model_name]), X_train, y_train, cv, model_name, "Unweighted"
        )
        balanced_pipe = clone(pipes[model_name])
        balanced_pipe.set_params(classifier__class_weight="balanced")
        balanced = _summarize_cv(
            balanced_pipe, X_train, y_train, cv, model_name, "Balanced"
        )
        strategies[model_name] = {
            "unweighted": {
                "average_precision": unweighted["average_precision_mean"],
                "roc_auc": unweighted["roc_auc_mean"],
                "recall": unweighted["recall_mean"],
                "f1": unweighted["f1_mean"],
            },
            "balanced_class_weight": {
                "average_precision": balanced["average_precision_mean"],
                "roc_auc": balanced["roc_auc_mean"],
                "recall": balanced["recall_mean"],
                "f1": balanced["f1_mean"],
            },
        }

    # GradientBoosting sample weighting inside explicit folds
    gb_unw = _summarize_cv(
        clone(pipes["GradientBoosting"]), X_train, y_train, cv, "GradientBoosting", "Unweighted"
    )
    fold_aps, fold_aucs, fold_recalls, fold_f1s = [], [], [], []
    for tr_idx, va_idx in cv.split(X_train, y_train):
        X_tr_f, y_tr_f = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
        X_va_f, y_va_f = X_train.iloc[va_idx], y_train.iloc[va_idx]
        sw = compute_sample_weight(class_weight="balanced", y=y_tr_f)
        gb_bal = clone(pipes["GradientBoosting"])
        gb_bal.fit(X_tr_f, y_tr_f, classifier__sample_weight=sw)
        probs = gb_bal.predict_proba(X_va_f)[:, 1]
        preds = (probs >= 0.50).astype(int)
        fold_aps.append(average_precision_score(y_va_f, probs))
        fold_aucs.append(roc_auc_score(y_va_f, probs))
        fold_recalls.append(recall_score(y_va_f, preds, zero_division=0))
        fold_f1s.append(f1_score(y_va_f, preds, zero_division=0))

    strategies["GradientBoosting"] = {
        "unweighted": {
            "average_precision": gb_unw["average_precision_mean"],
            "roc_auc": gb_unw["roc_auc_mean"],
            "recall": gb_unw["recall_mean"],
            "f1": gb_unw["f1_mean"],
        },
        "balanced_sample_weight": {
            "average_precision": round(float(np.mean(fold_aps)), 4),
            "roc_auc": round(float(np.mean(fold_aucs)), 4),
            "recall": round(float(np.mean(fold_recalls)), 4),
            "f1": round(float(np.mean(fold_f1s)), 4),
        },
    }

    return {
        "positive_prevalence_train_pct": round(float(y_train.mean() * 100), 2),
        "strategies_tested": strategies,
        "selected_approach": (
            "Include class_weight in hyperparameter tuning search space for LR, DT, "
            "and RF alongside training-only OOF threshold optimization; avoid "
            "blind SMOTE on one-hot-encoded mixed tabular features."
        ),
    }


def tune_classifiers(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
    include_engineered: bool,
    baseline_cv_rows: list[dict[str, Any]],
) -> tuple[dict[str, Pipeline], dict[str, Any], list[dict[str, Any]]]:
    """Run bounded GridSearchCV / RandomizedSearchCV on all 5 genuine models."""
    rs = config.RANDOM_STATE
    base_pipes = build_base_model_pipelines(X_train, include_engineered=include_engineered)
    baseline_ap_map = {r["model"]: r["average_precision_mean"] for r in baseline_cv_rows}

    search_specs: dict[str, dict[str, Any]] = {
        "LogisticRegression": {
            "method": "GridSearchCV",
            "params": {
                "classifier__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
                "classifier__class_weight": [None, "balanced"],
                "classifier__solver": ["lbfgs"],
            },
        },
        "DecisionTree": {
            "method": "RandomizedSearchCV",
            "n_iter": 20,
            "params": {
                "classifier__max_depth": [3, 4, 5, 7, None],
                "classifier__min_samples_split": [2, 10, 20],
                "classifier__min_samples_leaf": [1, 5, 10],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "RandomForest": {
            "method": "RandomizedSearchCV",
            "n_iter": 20,
            "params": {
                "classifier__n_estimators": [150, 300],
                "classifier__max_depth": [6, 10, 14, None],
                "classifier__min_samples_leaf": [1, 3, 5],
                "classifier__max_features": ["sqrt", 0.5],
                "classifier__class_weight": [None, "balanced", "balanced_subsample"],
            },
        },
        "GradientBoosting": {
            "method": "RandomizedSearchCV",
            "n_iter": 20,
            "params": {
                "classifier__n_estimators": [100, 150, 250],
                "classifier__learning_rate": [0.03, 0.05, 0.1],
                "classifier__max_depth": [2, 3, 4],
                "classifier__subsample": [0.8, 1.0],
                "classifier__min_samples_leaf": [1, 5, 10],
            },
        },
        "KNeighbors": {
            "method": "GridSearchCV",
            "params": {
                "classifier__n_neighbors": [5, 9, 13, 17, 21, 25],
                "classifier__weights": ["uniform", "distance"],
                "classifier__metric": ["euclidean", "manhattan"],
            },
        },
    }

    tuned_pipelines: dict[str, Pipeline] = {"DummyClassifier": clone(base_pipes["DummyClassifier"])}
    tuning_report: dict[str, Any] = {}
    tuned_cv_rows: list[dict[str, Any]] = []

    for model_name, spec in search_specs.items():
        t0 = time.perf_counter()
        pipe = clone(base_pipes[model_name])

        if spec["method"] == "GridSearchCV":
            search = GridSearchCV(
                estimator=pipe,
                param_grid=spec["params"],
                scoring="average_precision",
                cv=cv,
                n_jobs=-1,
                refit=True,
            )
        else:
            search = RandomizedSearchCV(
                estimator=pipe,
                param_distributions=spec["params"],
                n_iter=spec["n_iter"],
                scoring="average_precision",
                cv=cv,
                random_state=rs,
                n_jobs=-1,
                refit=True,
            )

        search.fit(X_train, y_train)
        duration_sec = round(time.perf_counter() - t0, 2)

        best_est = clone(search.best_estimator_)
        tuned_pipelines[model_name] = best_est

        # Compute full 7-metric CV summary on the tuned configuration using identical folds
        tuned_row = _summarize_cv(
            best_est, X_train, y_train, cv, model_name, "Tuned CV (5-Fold)"
        )
        tuned_cv_rows.append(tuned_row)

        base_ap = baseline_ap_map[model_name]
        tuned_ap = tuned_row["average_precision_mean"]

        clean_best_params = {
            k.replace("classifier__", ""): v for k, v in search.best_params_.items()
        }
        clean_space = {
            k.replace("classifier__", ""): v for k, v in spec["params"].items()
        }
        tuning_report[model_name] = {
            "search_method": spec["method"],
            "candidate_configurations": int(len(search.cv_results_["params"])),
            "search_space": clean_space,
            "best_params": clean_best_params,
            "baseline_cv_ap": base_ap,
            "tuned_cv_ap": tuned_ap,
            "ap_improvement": round(tuned_ap - base_ap, 4),
            "tuned_cv_roc_auc": tuned_row["roc_auc_mean"],
            "tuned_cv_f1": tuned_row["f1_mean"],
            "duration_seconds": duration_sec,
        }

    return tuned_pipelines, tuning_report, tuned_cv_rows


def assess_calibration_and_threshold(
    champion_pipeline: Pipeline,
    champion_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> tuple[Any, dict[str, Any], pd.DataFrame, np.ndarray, np.ndarray]:
    """Assess OOF probability calibration and select F1-maximizing threshold on train OOF."""
    oof_raw_probs = cross_val_predict(
        clone(champion_pipeline),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    raw_brier = round(float(brier_score_loss(y_train, oof_raw_probs)), 4)
    raw_ap = round(float(average_precision_score(y_train, oof_raw_probs)), 4)

    cal_estimator = CalibratedClassifierCV(
        estimator=clone(champion_pipeline),
        method="sigmoid",
        cv=cv,
    )
    oof_cal_probs = cross_val_predict(
        cal_estimator,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    cal_brier = round(float(brier_score_loss(y_train, oof_cal_probs)), 4)
    cal_ap = round(float(average_precision_score(y_train, oof_cal_probs)), 4)

    # Adopt sigmoid calibration only if it improves Brier score without hurting AP (> 0.005)
    use_calibrated = (cal_brier < raw_brier) and ((raw_ap - cal_ap) <= 0.005)
    selected_unfitted_model = cal_estimator if use_calibrated else clone(champion_pipeline)
    active_oof_probs = oof_cal_probs if use_calibrated else oof_raw_probs

    # Threshold sweep (0.05 .. 0.95) on training OOF probabilities only
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    threshold_rows: list[dict[str, Any]] = []
    for thr in thresholds:
        preds = (active_oof_probs >= thr).astype(int)
        threshold_rows.append(
            {
                "threshold": float(thr),
                "precision": round(float(precision_score(y_train, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_train, preds, zero_division=0)), 4),
                "f1": round(float(f1_score(y_train, preds, zero_division=0)), 4),
                "balanced_accuracy": round(float(balanced_accuracy_score(y_train, preds)), 4),
                "accuracy": round(float(accuracy_score(y_train, preds)), 4),
            }
        )
    threshold_df = pd.DataFrame(threshold_rows)

    # Select threshold maximizing positive-class F1 on training OOF
    best_idx = int(threshold_df["f1"].idxmax())
    best_row = threshold_df.iloc[best_idx]
    optimized_threshold = float(best_row["threshold"])

    default_row = threshold_df.loc[threshold_df["threshold"] == 0.50].iloc[0]

    calibration_and_threshold_summary = {
        "champion_algorithm": champion_name,
        "calibration": {
            "method_evaluated": "sigmoid (Platt scaling via 5-fold CalibratedClassifierCV)",
            "uncalibrated_oof_brier": raw_brier,
            "calibrated_oof_brier": cal_brier,
            "uncalibrated_oof_ap": raw_ap,
            "calibrated_oof_ap": cal_ap,
            "calibration_adopted": use_calibrated,
            "calibration_method_final": "sigmoid" if use_calibrated else "none (raw probabilities)",
            "notes": (
                "Sigmoid calibration adopted because training OOF Brier score improved without degrading Average Precision."
                if use_calibrated
                else "Uncalibrated probabilities retained because sigmoid calibration did not yield a net improvement in Brier score and Average Precision."
            ),
        },
        "threshold_optimization": {
            "objective": "Maximize positive-class F1-score on training 5-fold out-of-fold probabilities",
            "default_threshold": 0.50,
            "default_oof_metrics": default_row.to_dict(),
            "optimized_threshold": optimized_threshold,
            "optimized_oof_metrics": best_row.to_dict(),
        },
    }
    return (
        selected_unfitted_model,
        calibration_and_threshold_summary,
        threshold_df,
        oof_raw_probs,
        oof_cal_probs,
    )


def _render_training_report(
    split_manifest: dict[str, Any],
    exclusion_policy: dict[str, Any],
    fe_exp: dict[str, Any],
    imbalance_exp: dict[str, Any],
    cv_df: pd.DataFrame,
    tuning_report: dict[str, Any],
    cal_thr: dict[str, Any],
    champion_name: str,
    serialization_verified: bool,
    run_id: str,
) -> str:
    """Create a structured Markdown summary of the training & selection workflow."""
    lines = [
        "# Model Training Report — AttritionAI (Project ID: 104)",
        "",
        f"- **Run ID:** `{run_id}`",
        f"- **Stratified Split:** Train = `{split_manifest['train_records']}` "
        f"({split_manifest['train_distribution']['yes_1']} Yes / {split_manifest['train_distribution']['no_0']} No, "
        f"{split_manifest['train_distribution']['attrition_rate_pct']}%), "
        f"Test = `{split_manifest['test_records']}` "
        f"({split_manifest['test_distribution']['yes_1']} Yes / {split_manifest['test_distribution']['no_0']} No, "
        f"{split_manifest['test_distribution']['attrition_rate_pct']}%)",
        f"- **Random Seed:** `{config.RANDOM_STATE}` | **CV:** `{config.CV_FOLDS}-fold StratifiedKFold (shuffle=True)`",
        "",
        "## 1. Feature Inclusion & Exclusion Policy",
        "",
        f"- **Excluded Non-Predictive Columns:** `{exclusion_policy['excluded_non_predictive']}`",
        f"- **Excluded Sensitive Demographic Columns:** `{exclusion_policy['excluded_sensitive_demographics']}`",
        f"- **Rationale:** {exclusion_policy['rationale']}",
        "",
        "## 2. Feature Engineering Experiment (Training CV Only)",
        "",
        f"- **Decision:** {fe_exp['decision_rationale']}",
        "",
        "| Model | Original 27-Feature AP | Engineered 31-Feature AP | AP Delta |",
        "|---|---:|---:|---:|",
    ]
    for m_name, comp in fe_exp["comparisons"].items():
        lines.append(
            f"| {m_name} | {comp['original_ap']:.4f} | {comp['engineered_ap']:.4f} | {comp['ap_delta']:+.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Baseline & Tuned 5-Fold Cross-Validation Results",
            "",
            "| Stage | Model | Accuracy | Bal. Acc | Precision | Recall | F1 | ROC-AUC | Avg. Precision |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in cv_df.iterrows():
        lines.append(
            f"| {r['stage']} | {r['model']} | {r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f} | "
            f"{r['balanced_accuracy_mean']:.4f} | {r['precision_mean']:.4f} | "
            f"{r['recall_mean']:.4f} | {r['f1_mean']:.4f} | "
            f"{r['roc_auc_mean']:.4f} ± {r['roc_auc_std']:.4f} | "
            f"{r['average_precision_mean']:.4f} ± {r['average_precision_std']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Hyperparameter Tuning Summary (Training CV Only)",
            "",
            "> **Note:** Tuned CV scores are model-selection estimates, not independent generalization metrics.",
            "",
            "| Algorithm | Search Method | Candidates | Baseline CV AP | Tuned CV AP | Delta | Duration (s) | Best Parameters |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for m_name, info in tuning_report.items():
        lines.append(
            f"| {m_name} | {info['search_method']} | {info['candidate_configurations']} | "
            f"{info['baseline_cv_ap']:.4f} | {info['tuned_cv_ap']:.4f} | {info['ap_improvement']:+.4f} | "
            f"{info['duration_seconds']:.2f} | `{info['best_params']}` |"
        )

    cal = cal_thr["calibration"]
    thr = cal_thr["threshold_optimization"]
    lines.extend(
        [
            "",
            f"## 5. Champion Selection, Calibration & Threshold Optimization (`{champion_name}`)",
            "",
            f"- **Selected Champion (highest Tuned CV Average Precision):** `{champion_name}`",
            f"- **Calibration Assessment:** Uncalibrated OOF Brier = `{cal['uncalibrated_oof_brier']:.4f}`, "
            f"Sigmoid OOF Brier = `{cal['calibrated_oof_brier']:.4f}` -> **{cal['calibration_method_final']}**",
            f"- **Default Threshold (0.50) Train OOF:** F1 = `{thr['default_oof_metrics']['f1']:.4f}`, "
            f"Precision = `{thr['default_oof_metrics']['precision']:.4f}`, Recall = `{thr['default_oof_metrics']['recall']:.4f}`",
            f"- **Optimized Threshold (`{thr['optimized_threshold']:.2f}`) Train OOF:** F1 = `{thr['optimized_oof_metrics']['f1']:.4f}`, "
            f"Precision = `{thr['optimized_oof_metrics']['precision']:.4f}`, Recall = `{thr['optimized_oof_metrics']['recall']:.4f}`",
            f"- **Imbalance Handling:** {imbalance_exp['selected_approach']}",
            f"- **Serialization Round-Trip Verified:** `{serialization_verified}`",
        ]
    )
    return "\n".join(lines)


def run_training_pipeline(dataset_path: str | Path | None = None) -> dict[str, Any]:
    """Execute the complete Phase 2 training, tuning, calibration, and evaluation run."""
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    full_df, data_meta = load_dataset_with_metadata(dataset_path)

    # 1. Leakage-safe stratified split
    train_df, test_df, split_manifest = create_stratified_split(
        full_df, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )
    save_split_manifest(split_manifest)

    X_train, y_train = split_features_and_target(train_df, include_sensitive=False)
    X_test, y_test = split_features_and_target(test_df, include_sensitive=False)

    cv = StratifiedKFold(
        n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )

    # 2. Training-only Feature Engineering & Imbalance Experiments
    fe_exp = run_feature_engineering_experiment(X_train, y_train, cv)
    use_engineered = bool(fe_exp["retained"])
    imbalance_exp = run_imbalance_strategy_experiment(
        X_train, y_train, cv, include_engineered=use_engineered
    )

    # 3. Baseline 5-fold CV across all 6 models
    base_pipelines = build_base_model_pipelines(
        X_train, include_engineered=use_engineered
    )
    baseline_cv_rows = [
        _summarize_cv(pipe, X_train, y_train, cv, name, "Baseline CV (5-Fold)")
        for name, pipe in base_pipelines.items()
    ]

    # 4. Bounded Hyperparameter Tuning on 5 genuine classifiers
    tuned_pipelines, tuning_report, tuned_cv_rows = tune_classifiers(
        X_train, y_train, cv, use_engineered, baseline_cv_rows
    )

    cv_df = pd.DataFrame(baseline_cv_rows + tuned_cv_rows)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cv_df.to_csv(config.CV_RESULTS_CSV_PATH, index=False)

    # 5. Select Champion strictly on Tuned Training CV Average Precision
    tuned_sorted = sorted(
        tuned_cv_rows,
        key=lambda r: (r["average_precision_mean"], r["roc_auc_mean"]),
        reverse=True,
    )
    champion_name = str(tuned_sorted[0]["model"])
    champion_uncalibrated_pipe = clone(tuned_pipelines[champion_name])

    # 6. Training-only Probability Calibration & Threshold Optimization
    (
        champion_final_unfitted,
        cal_thr_summary,
        threshold_df,
        oof_raw_probs,
        oof_cal_probs,
    ) = assess_calibration_and_threshold(
        champion_uncalibrated_pipe, champion_name, X_train, y_train, cv
    )
    threshold_df.to_csv(config.THRESHOLD_ANALYSIS_CSV_PATH, index=False)

    # 7. Fit frozen models on full X_train, y_train
    fitted_models: dict[str, Any] = {}
    for name, pipe in tuned_pipelines.items():
        if name == champion_name:
            model = clone(champion_final_unfitted)
        else:
            model = clone(pipe)
        model.fit(X_train, y_train)
        fitted_models[name] = model

    best_model = fitted_models[champion_name]
    optimized_threshold = float(
        cal_thr_summary["threshold_optimization"]["optimized_threshold"]
    )

    # 8. Single-pass Held-Out Evaluation + Feature Importance + Fairness + Figures
    test_results, comparison_df, test_probs = evaluate_models_on_test(
        fitted_models, X_test, y_test, champion_name, optimized_threshold
    )
    importance_df = compute_feature_importance_summary(
        fitted_models, champion_uncalibrated_pipe, X_train, y_train
    )
    fairness_report = compute_fairness_analysis(
        best_model, test_df, X_test, y_test, optimized_threshold
    )
    saved_figures = generate_model_figures(
        cv_df=cv_df,
        comparison_df=comparison_df,
        test_probs=test_probs,
        y_test=y_test,
        champion_name=champion_name,
        optimized_threshold=optimized_threshold,
        oof_raw_probs=oof_raw_probs,
        oof_cal_probs=oof_cal_probs,
        y_train=y_train,
        threshold_df=threshold_df,
        importance_df=importance_df,
    )
    save_evaluation_reports(
        test_results=test_results,
        comparison_df=comparison_df,
        importance_df=importance_df,
        fairness_report=fairness_report,
        champion_name=champion_name,
        optimized_threshold=optimized_threshold,
        saved_figures=saved_figures,
        dataset_sha256=data_meta["sha256"],
        run_id=run_id,
    )

    # 9. Persist Models & Metadata Artifacts
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.CANDIDATE_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, config.BEST_MODEL_PATH)
    for name, model in fitted_models.items():
        joblib.dump(model, config.CANDIDATE_MODELS_DIR / f"{name}.joblib")

    # Reload verification
    reloaded_model = joblib.load(config.BEST_MODEL_PATH)
    pre_save_probs = best_model.predict_proba(X_test)[:, 1]
    post_load_probs = reloaded_model.predict_proba(X_test)[:, 1]
    serialization_verified = bool(np.allclose(pre_save_probs, post_load_probs, atol=1e-12))
    if not serialization_verified:
        raise RuntimeError("Reloaded model predictions do not match pre-serialization outputs!")

    # Compute transformed feature count from fitted champion preprocessor
    if hasattr(best_model, "named_steps"):
        transformed_names = get_transformed_feature_names(best_model.named_steps["preprocessor"])
    else:
        # CalibratedClassifierCV wraps calibrated_classifiers_
        base_fitted = best_model.calibrated_classifiers_[0].estimator
        transformed_names = get_transformed_feature_names(base_fitted.named_steps["preprocessor"])

    col_groups = classify_modeling_columns(X_train, include_engineered=use_engineered)
    exclusion_policy = get_feature_exclusion_policy(include_sensitive=False)

    feature_schema = {
        "input_features": list(X_train.columns),
        "input_feature_count": int(X_train.shape[1]),
        "transformed_feature_count": int(len(transformed_names)),
        "transformed_feature_names": transformed_names,
        "numeric_features": col_groups["numeric_features"],
        "continuous_features": col_groups["continuous_features"],
        "ordinal_features": col_groups["ordinal_features"],
        "categorical_features": col_groups["categorical_features"],
        "categorical_allowed_values": {
            col: sorted(X_train[col].dropna().astype(str).unique().tolist())
            for col in col_groups["categorical_features"]
        },
        "numeric_reference_ranges": {
            col: {
                "min": float(X_train[col].min()),
                "max": float(X_train[col].max()),
                "median": float(X_train[col].median()),
            }
            for col in col_groups["numeric_features"]
            if col in X_train.columns
        },
        "engineered_features_retained": use_engineered,
        "excluded_columns": list(config.EXCLUDED_MODEL_COLUMNS),
    }
    config.FEATURE_SCHEMA_PATH.write_text(
        json.dumps(feature_schema, indent=2), encoding="utf-8"
    )

    decision_threshold_doc = {
        "optimized_threshold": optimized_threshold,
        "default_threshold": config.DEFAULT_THRESHOLD,
        "selection_objective": cal_thr_summary["threshold_optimization"]["objective"],
        "train_oof_metrics_at_optimized": cal_thr_summary["threshold_optimization"][
            "optimized_oof_metrics"
        ],
        "risk_bands": config.RISK_BANDS,
        "disclaimer": (
            "Risk bands are illustrative presentation categories and are distinct "
            "from the optimized binary decision threshold."
        ),
    }
    config.DECISION_THRESHOLD_PATH.write_text(
        json.dumps(decision_threshold_doc, indent=2), encoding="utf-8"
    )

    champion_cv_row = next(r for r in tuned_cv_rows if r["model"] == champion_name)
    model_metadata = {
        "run_id": run_id,
        "selected_algorithm": champion_name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": data_meta["sha256"],
        "dataset_dimensions": {
            "total_records": data_meta["rows"],
            "total_columns": data_meta["columns"],
            "train_records": split_manifest["train_records"],
            "test_records": split_manifest["test_records"],
        },
        "included_features": list(X_train.columns),
        "excluded_features": list(config.EXCLUDED_MODEL_COLUMNS),
        "engineered_features_retained": use_engineered,
        "hyperparameters": tuning_report[champion_name]["best_params"],
        "cv_metrics": champion_cv_row,
        "held_out_test_metrics": test_results[champion_name],
        "classification_threshold": optimized_threshold,
        "calibration_method": cal_thr_summary["calibration"]["calibration_method_final"],
        "calibration_summary": cal_thr_summary["calibration"],
        "random_seed": config.RANDOM_STATE,
        "serialization_verified": serialization_verified,
        "package_versions": {
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
            "streamlit": streamlit.__version__,
            "plotly": plotly.__version__,
            "seaborn": seaborn.__version__,
            "matplotlib": matplotlib.__version__,
            "shap": shap.__version__,
        },
    }
    config.MODEL_METADATA_PATH.write_text(
        json.dumps(model_metadata, indent=2), encoding="utf-8"
    )

    hyperparam_payload = {
        "run_id": run_id,
        "feature_engineering_experiment": fe_exp,
        "imbalance_experiment": imbalance_exp,
        "tuning_results": tuning_report,
        "calibration_and_threshold": cal_thr_summary,
    }
    config.HYPERPARAMETER_RESULTS_JSON_PATH.write_text(
        json.dumps(hyperparam_payload, indent=2), encoding="utf-8"
    )

    training_manifest = {
        "run_id": run_id,
        "dataset_path": data_meta["relative_path"],
        "dataset_sha256": data_meta["sha256"],
        "split_manifest_path": str(config.SPLIT_MANIFEST_PATH.relative_to(config.BASE_DIR)).replace("\\", "/"),
        "best_model_path": str(config.BEST_MODEL_PATH.relative_to(config.BASE_DIR)).replace("\\", "/"),
        "champion_algorithm": champion_name,
        "optimized_threshold": optimized_threshold,
        "serialization_verified": serialization_verified,
    }
    config.TRAINING_MANIFEST_PATH.write_text(
        json.dumps(training_manifest, indent=2), encoding="utf-8"
    )

    training_md = _render_training_report(
        split_manifest=split_manifest,
        exclusion_policy=exclusion_policy,
        fe_exp=fe_exp,
        imbalance_exp=imbalance_exp,
        cv_df=cv_df,
        tuning_report=tuning_report,
        cal_thr=cal_thr_summary,
        champion_name=champion_name,
        serialization_verified=serialization_verified,
        run_id=run_id,
    )
    config.MODEL_TRAINING_REPORT_PATH.write_text(training_md, encoding="utf-8")

    return model_metadata


if __name__ == "__main__":
    meta = run_training_pipeline()
    print(
        f"Training complete | Champion={meta['selected_algorithm']} | "
        f"CV AP={meta['cv_metrics']['average_precision_mean']:.4f} | "
        f"Test AP={meta['held_out_test_metrics']['at_default_0_50']['average_precision']:.4f} | "
        f"Threshold={meta['classification_threshold']:.2f} | "
        f"SerializationVerified={meta['serialization_verified']}"
    )
