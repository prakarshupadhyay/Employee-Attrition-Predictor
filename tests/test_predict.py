"""Automated tests for Phase 2 prediction engine, input validation, and saved artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import config
from src.predict import (
    ModelNotAvailableError,
    PredictionInputError,
    classify_risk_band,
    load_prediction_artifacts,
    predict_batch,
    predict_single,
)


def _load_real_sample_rows(n: int = 4) -> pd.DataFrame:
    """Load real rows from the held-out test indices for inference verification."""
    artifacts = load_prediction_artifacts()
    split = json.loads(config.SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    raw = pd.read_csv(config.RAW_DATASET_PATH, encoding="utf-8-sig")
    cols = artifacts.feature_schema["input_features"]
    return raw.loc[split["test_indices"][:n], cols].copy()


def test_risk_band_classification_boundaries() -> None:
    assert classify_risk_band(0.0) == "Low"
    assert classify_risk_band(0.2999) == "Low"
    assert classify_risk_band(0.30) == "Moderate"
    assert classify_risk_band(0.5999) == "Moderate"
    assert classify_risk_band(0.60) == "High"
    assert classify_risk_band(1.0) == "High"

    with pytest.raises(ValueError):
        classify_risk_band(1.2)


def test_missing_model_artifacts_raises_explicit_error(tmp_path: Path) -> None:
    with pytest.raises(ModelNotAvailableError):
        load_prediction_artifacts(
            model_path=tmp_path / "missing.joblib",
            metadata_path=tmp_path / "meta.json",
            schema_path=tmp_path / "schema.json",
            threshold_path=tmp_path / "thr.json",
        )


def test_predict_single_and_batch_on_real_artifacts() -> None:
    if not config.BEST_MODEL_PATH.exists():
        pytest.skip("Trained model artifacts not generated yet.")

    artifacts = load_prediction_artifacts()
    sample_df = _load_real_sample_rows(n=5)
    sample_df.index = [101, 202, 303, 404, 505]

    single_dict = sample_df.iloc[0].to_dict()
    single_out = predict_single(single_dict, artifacts=artifacts)

    assert set(single_out.keys()) == {
        "predicted_class",
        "predicted_label",
        "attrition_probability",
        "retention_probability",
        "decision_threshold",
        "risk_level",
        "model_name",
    }
    assert single_out["predicted_class"] in (0, 1)
    assert single_out["predicted_label"] in ("Yes", "No")
    assert 0.0 <= single_out["attrition_probability"] <= 1.0
    assert single_out["attrition_probability"] + single_out["retention_probability"] == pytest.approx(
        1.0, abs=1e-3
    )

    batch_out = predict_batch(sample_df, artifacts=artifacts)
    assert list(batch_out.index) == [101, 202, 303, 404, 505]
    assert len(batch_out) == 5
    assert batch_out.iloc[0]["attrition_probability"] == single_out["attrition_probability"]


def test_predict_handles_unknown_category_gracefully() -> None:
    if not config.BEST_MODEL_PATH.exists():
        pytest.skip("Trained model artifacts not generated yet.")

    artifacts = load_prediction_artifacts()
    sample_df = _load_real_sample_rows(n=2)
    sample_df.iloc[0, sample_df.columns.get_loc("JobRole")] = "Brand New Role"
    out = predict_batch(sample_df, artifacts=artifacts)
    assert len(out) == 2
    assert np.all((out["attrition_probability"] >= 0.0) & (out["attrition_probability"] <= 1.0))


def test_predict_rejects_missing_columns_invalid_numbers_and_empty_inputs(
    tmp_path: Path,
) -> None:
    if not config.BEST_MODEL_PATH.exists():
        pytest.skip("Trained model artifacts not generated yet.")

    artifacts = load_prediction_artifacts()
    sample_df = _load_real_sample_rows(n=2)

    # Missing required feature column
    with pytest.raises(PredictionInputError):
        predict_batch(sample_df.drop(columns=["MonthlyIncome"]), artifacts=artifacts)

    with pytest.raises(PredictionInputError):
        bad_dict = sample_df.iloc[0].to_dict()
        bad_dict.pop("OverTime")
        predict_single(bad_dict, artifacts=artifacts)

    # Invalid numerical string
    bad_num = sample_df.copy()
    bad_num["MonthlyIncome"] = ["not_a_number", 5000]
    with pytest.raises(PredictionInputError):
        predict_batch(bad_num, artifacts=artifacts)

    # Empty DataFrame
    with pytest.raises(PredictionInputError):
        predict_batch(sample_df.iloc[0:0], artifacts=artifacts)

    # Empty CSV path
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(PredictionInputError):
        predict_batch(empty_csv, artifacts=artifacts)
