"""Automated tests for SHAP explainability alignment, additivity, and probability reconstruction."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import config
from src.explainability import (
    ExplainabilityError,
    build_shap_explainer,
    compute_global_shap_importance,
    explain_individual_prediction,
)
from src.predict import load_prediction_artifacts


def test_shap_alignment_dimensions_additivity_and_probability_reconstruction() -> None:
    if not config.BEST_MODEL_PATH.exists():
        pytest.skip("Trained model artifacts not generated yet.")

    artifacts = load_prediction_artifacts()
    bundle = build_shap_explainer(artifacts.model)

    assert len(bundle.transformed_feature_names) == 49
    assert len(bundle.input_feature_names) == 27
    # 27 base inputs + 4 engineered features = 31 grouped features
    assert len(bundle.grouped_feature_names) == 31
    assert bundle.background_sample_count == 1176

    # Check global SHAP output dimensions
    global_df = compute_global_shap_importance(bundle, artifacts.model, top_n=10)
    assert len(global_df) == 10
    assert (global_df["mean_abs_shap_logit"] >= 0.0).all()

    # Verify individual explanation additivity and sigmoid reconstruction on 3 held-out rows
    raw_df = pd.read_csv(config.RAW_DATASET_PATH, encoding="utf-8-sig")
    split = json.loads(config.SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    for idx in split["test_indices"][:3]:
        row_df = raw_df.loc[[idx], list(bundle.input_feature_names)].copy()
        exp = explain_individual_prediction(bundle, artifacts.model, row_df, top_n=10)

        assert exp["units"] == "log-odds (logit)"
        assert exp["additivity_error"] < 1e-9
        assert exp["probability_reconstruction_error"] < 1e-9
        assert len(exp["top_contributions"]) == 10
        assert len(exp["all_contributions"]) == 31
        assert exp["all_contributions"]["shap_logit"].sum() == pytest.approx(
            exp["shap_sum_logit"], abs=1e-5
        )


def test_shap_rejects_multi_row_individual_explanation() -> None:
    if not config.BEST_MODEL_PATH.exists():
        pytest.skip("Trained model artifacts not generated yet.")

    artifacts = load_prediction_artifacts()
    bundle = build_shap_explainer(artifacts.model)
    raw_df = pd.read_csv(config.RAW_DATASET_PATH, encoding="utf-8-sig")
    two_rows = raw_df.iloc[:2][list(bundle.input_feature_names)]

    with pytest.raises(ExplainabilityError):
        explain_individual_prediction(bundle, artifacts.model, two_rows)
