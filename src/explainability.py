"""SHAP explainability utilities for AttritionAI (Project ID: 104).

Uses ``shap.LinearExplainer`` on the frozen Logistic Regression pipeline and a
deterministic training-only background dataset. All SHAP values are explicitly
documented in log-odds (logit) space and mathematically verified for additivity
and sigmoid probability reconstruction.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import shap

import config
from src.feature_engineering import ENGINEERED_FEATURE_NAMES, add_engineered_features
from src.preprocessing import (
    get_transformed_feature_names,
    map_transformed_to_original_feature,
    split_features_and_target,
)

HUMAN_FEATURE_LABELS: dict[str, str] = {
    "BusinessTravel": "Business Travel",
    "DailyRate": "Daily Rate",
    "Department": "Department",
    "DistanceFromHome": "Distance From Home",
    "Education": "Education Level",
    "EducationField": "Education Field",
    "EnvironmentSatisfaction": "Environment Satisfaction",
    "HourlyRate": "Hourly Rate",
    "JobInvolvement": "Job Involvement",
    "JobLevel": "Job Level",
    "JobRole": "Job Role",
    "JobSatisfaction": "Job Satisfaction",
    "MonthlyIncome": "Monthly Income",
    "MonthlyRate": "Monthly Rate",
    "NumCompaniesWorked": "Companies Worked",
    "OverTime": "Overtime",
    "PercentSalaryHike": "Salary Hike (%)",
    "PerformanceRating": "Performance Rating",
    "RelationshipSatisfaction": "Relationship Satisfaction",
    "StockOptionLevel": "Stock Option Level",
    "TotalWorkingYears": "Total Working Years",
    "TrainingTimesLastYear": "Trainings Last Year",
    "WorkLifeBalance": "Work-Life Balance",
    "YearsAtCompany": "Years at Company",
    "YearsInCurrentRole": "Years in Current Role",
    "YearsSinceLastPromotion": "Years Since Last Promotion",
    "YearsWithCurrManager": "Years With Current Manager",
    "TenureToTotalExperienceRatio": "Tenure / Exp Ratio (Eng.)",
    "PromotionStagnationRatio": "Promo Gap / Tenure (Eng.)",
    "RoleDurationRatio": "Role / Tenure Ratio (Eng.)",
    "ManagerDurationRatio": "Manager / Tenure Ratio (Eng.)",
}


class ExplainabilityError(Exception):
    """Raised when SHAP explanation generation or alignment fails."""


@dataclass(frozen=True)
class ShapExplanationBundle:
    """Cached container holding the deterministic training-background SHAP explainer."""

    explainer: shap.LinearExplainer
    base_value_logit: float
    transformed_feature_names: tuple[str, ...]
    input_feature_names: tuple[str, ...]
    grouped_feature_names: tuple[str, ...]
    transformed_to_group_index: tuple[int, ...]
    background_sample_count: int


def _sigmoid(logit: float) -> float:
    """Convert log-odds score to probability in [0, 1]."""
    return float(1.0 / (1.0 + np.exp(-np.clip(logit, -500.0, 500.0))))


def load_training_predictors(
    dataset_path: Any = None,
    split_manifest_path: Any = None,
) -> pd.DataFrame:
    """Load the deterministic training-only predictor partition using split_manifest.json."""
    ds_path = dataset_path or config.RAW_DATASET_PATH
    sp_path = split_manifest_path or config.SPLIT_MANIFEST_PATH
    raw_df = pd.read_csv(ds_path, encoding="utf-8-sig")
    manifest = json.loads(sp_path.read_text(encoding="utf-8"))
    train_df = raw_df.loc[manifest["train_indices"]].copy()
    X_train, _ = split_features_and_target(train_df, include_sensitive=False)
    return X_train


def build_shap_explainer(
    fitted_pipeline: Any,
    X_train_background: pd.DataFrame | None = None,
) -> ShapExplanationBundle:
    """Initialize a deterministic ``shap.LinearExplainer`` on the frozen pipeline."""
    if not hasattr(fitted_pipeline, "named_steps"):
        raise ExplainabilityError(
            "Expected a scikit-learn Pipeline with 'preprocessor' and 'classifier' steps."
        )

    preprocessor = fitted_pipeline.named_steps.get("preprocessor")
    classifier = fitted_pipeline.named_steps.get("classifier")
    if preprocessor is None or classifier is None:
        raise ExplainabilityError(
            "Pipeline is missing required 'preprocessor' or 'classifier' step."
        )
    if not hasattr(classifier, "coef_"):
        raise ExplainabilityError(
            f"Classifier '{type(classifier).__name__}' is not a linear model supported by LinearExplainer."
        )

    X_bg = X_train_background if X_train_background is not None else load_training_predictors()
    Xt_bg = np.asarray(preprocessor.transform(X_bg), dtype=float)
    transformed_names = tuple(get_transformed_feature_names(preprocessor))
    if Xt_bg.shape[1] != len(transformed_names):
        raise ExplainabilityError(
            f"Feature alignment mismatch: matrix has {Xt_bg.shape[1]} columns vs. "
            f"{len(transformed_names)} transformed feature names."
        )

    input_cols = list(X_bg.columns)
    mapped_groups = [
        map_transformed_to_original_feature(t_name, input_cols)
        for t_name in transformed_names
    ]
    unique_groups: list[str] = []
    for g in mapped_groups:
        if g not in unique_groups:
            unique_groups.append(g)
    group_idx_map = {g: i for i, g in enumerate(unique_groups)}
    transformed_to_group_idx = tuple(group_idx_map[g] for g in mapped_groups)

    masker = shap.maskers.Independent(Xt_bg, max_samples=len(Xt_bg))
    explainer = shap.LinearExplainer(classifier, masker=masker)
    base_val = float(np.atleast_1d(explainer.expected_value)[0])

    return ShapExplanationBundle(
        explainer=explainer,
        base_value_logit=base_val,
        transformed_feature_names=transformed_names,
        input_feature_names=tuple(input_cols),
        grouped_feature_names=tuple(unique_groups),
        transformed_to_group_index=transformed_to_group_idx,
        background_sample_count=int(len(Xt_bg)),
    )


def _group_shap_matrix(
    raw_shap_matrix: np.ndarray,
    bundle: ShapExplanationBundle,
) -> np.ndarray:
    """Aggregate one-hot dummy SHAP values per feature without double-counting."""
    n_rows = raw_shap_matrix.shape[0]
    n_groups = len(bundle.grouped_feature_names)
    grouped = np.zeros((n_rows, n_groups), dtype=float)
    for col_idx, grp_idx in enumerate(bundle.transformed_to_group_index):
        grouped[:, grp_idx] += raw_shap_matrix[:, col_idx]
    return grouped


def compute_global_shap_importance(
    bundle: ShapExplanationBundle,
    fitted_pipeline: Any,
    X_reference: pd.DataFrame | None = None,
    top_n: int = 10,
) -> pd.DataFrame:
    """Compute mean(|SHAP|) global importance in log-odds units over training samples."""
    X_ref = X_reference if X_reference is not None else load_training_predictors()
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    Xt_ref = np.asarray(preprocessor.transform(X_ref[list(bundle.input_feature_names)]), dtype=float)

    raw_sv = np.asarray(bundle.explainer.shap_values(Xt_ref), dtype=float)
    if raw_sv.shape != Xt_ref.shape:
        raise ExplainabilityError(
            f"SHAP output shape {raw_sv.shape} does not match transformed shape {Xt_ref.shape}."
        )

    grouped_sv = _group_shap_matrix(raw_sv, bundle)
    mean_abs = np.mean(np.abs(grouped_sv), axis=0)

    rows = []
    for feat_name, score in zip(bundle.grouped_feature_names, mean_abs):
        rows.append(
            {
                "feature": feat_name,
                "display_name": HUMAN_FEATURE_LABELS.get(feat_name, feat_name),
                "mean_abs_shap_logit": round(float(score), 6),
                "is_engineered": feat_name in ENGINEERED_FEATURE_NAMES,
            }
        )

    df_out = (
        pd.DataFrame(rows)
        .sort_values("mean_abs_shap_logit", ascending=False)
        .reset_index(drop=True)
    )
    return df_out.head(top_n) if top_n > 0 else df_out


def explain_individual_prediction(
    bundle: ShapExplanationBundle,
    fitted_pipeline: Any,
    employee_df: pd.DataFrame,
    top_n: int = 10,
) -> dict[str, Any]:
    """Compute and verify individual SHAP explanation in log-odds space for 1 row."""
    if len(employee_df) != 1:
        raise ExplainabilityError(
            f"Individual SHAP explanation expects exactly 1 row, got {len(employee_df)}."
        )

    aligned = employee_df[list(bundle.input_feature_names)].copy()
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    classifier = fitted_pipeline.named_steps["classifier"]

    Xt_row = np.asarray(preprocessor.transform(aligned), dtype=float)
    raw_sv = np.asarray(bundle.explainer.shap_values(Xt_row), dtype=float)
    if raw_sv.shape != (1, len(bundle.transformed_feature_names)):
        raise ExplainabilityError(
            f"Unexpected SHAP row shape {raw_sv.shape}; expected (1, {len(bundle.transformed_feature_names)})."
        )

    grouped_sv = _group_shap_matrix(raw_sv, bundle)[0]
    shap_sum = float(np.sum(grouped_sv))
    final_logit = float(bundle.base_value_logit + shap_sum)
    model_logit = float(classifier.decision_function(Xt_row)[0])
    reconstructed_prob = _sigmoid(final_logit)
    model_prob = float(fitted_pipeline.predict_proba(aligned)[0, 1])

    additivity_error = abs(final_logit - model_logit)
    prob_error = abs(reconstructed_prob - model_prob)
    if additivity_error > 1e-6 or prob_error > 1e-6:
        raise ExplainabilityError(
            f"SHAP verification failed (logit_err={additivity_error:.2e}, prob_err={prob_error:.2e})."
        )

    # Also compute engineered feature values so the display table shows actual ratios
    enriched = add_engineered_features(aligned).iloc[0]

    contributions: list[dict[str, Any]] = []
    for feat_name, sv_val in zip(bundle.grouped_feature_names, grouped_sv):
        raw_val = enriched.get(feat_name, aligned.iloc[0].get(feat_name))
        if isinstance(raw_val, (float, np.floating)):
            val_display = f"{float(raw_val):.2f}"
        else:
            val_display = str(raw_val)

        if sv_val > 0:
            direction = "Higher attrition output"
            sentence = "This feature contributed toward a higher predicted attrition output."
        elif sv_val < 0:
            direction = "Lower attrition output"
            sentence = "This feature contributed toward a lower predicted attrition output."
        else:
            direction = "Neutral"
            sentence = "This feature had virtually zero contribution to this prediction."

        contributions.append(
            {
                "feature": feat_name,
                "display_name": HUMAN_FEATURE_LABELS.get(feat_name, feat_name),
                "feature_value": val_display,
                "shap_logit": float(sv_val),
                "abs_shap_logit": float(abs(sv_val)),
                "direction": direction,
                "explanation": sentence,
                "is_engineered": feat_name in ENGINEERED_FEATURE_NAMES,
            }
        )

    contributions_df = (
        pd.DataFrame(contributions)
        .sort_values("abs_shap_logit", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "units": "log-odds (logit)",
        "base_value_logit": round(bundle.base_value_logit, 6),
        "shap_sum_logit": round(shap_sum, 6),
        "final_logit": round(final_logit, 6),
        "model_logit": round(model_logit, 6),
        "reconstructed_probability": round(reconstructed_prob, 6),
        "model_probability": round(model_prob, 6),
        "additivity_error": float(additivity_error),
        "probability_reconstruction_error": float(prob_error),
        "top_contributions": contributions_df.head(top_n),
        "all_contributions": contributions_df,
    }
