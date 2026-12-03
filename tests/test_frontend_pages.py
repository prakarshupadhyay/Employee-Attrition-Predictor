"""Automated tests for Phase 3 multipage Streamlit UI, form logic, and batch checks."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import config
from pages.batch_prediction import _build_sample_and_template_csv, inspect_batch_dataframe
from src.predict import load_prediction_artifacts
from src.ui_helpers import (
    get_default_employee_inputs,
    get_demo_employee_profiles,
    validate_employee_form_logic,
)


def test_all_six_pages_render_without_exceptions() -> None:
    """Verify app.py and every registered page execute cleanly in AppTest."""
    page_files = [
        "app.py",
        "pages/overview.py",
        "pages/dataset_analysis.py",
        "pages/model_comparison.py",
        "pages/individual_prediction.py",
        "pages/batch_prediction.py",
        "pages/about_project.py",
    ]
    for rel_path in page_files:
        at = AppTest.from_file(str(config.BASE_DIR / rel_path), default_timeout=30)
        at.run()
        assert not at.exception, f"Exception on page {rel_path}: {at.exception}"
        assert len(at.error) == 0, f"Unexpected error banner on {rel_path}: {at.error}"


def test_dataset_exploration_works_even_when_model_artifacts_missing(
    monkeypatch, tmp_path: Path
) -> None:
    """Dataset & Analysis page must remain functional if trained model files are absent."""
    import streamlit as st

    st.cache_resource.clear()
    monkeypatch.setattr(config, "BEST_MODEL_PATH", tmp_path / "missing_model.joblib")

    at = AppTest.from_file(
        str(config.BASE_DIR / "pages/dataset_analysis.py"), default_timeout=30
    )
    at.run()
    assert not at.exception
    assert len(at.error) == 0


def test_demo_employee_profiles_and_logical_validation() -> None:
    artifacts = load_prediction_artifacts()
    run_id = str(artifacts.metadata["run_id"])
    profiles = get_demo_employee_profiles(run_id)

    assert set(profiles.keys()) == {"low_risk", "high_risk"}
    for key in ("low_risk", "high_risk"):
        feats = profiles[key]["features"]
        assert len(feats) == 27
        assert validate_employee_form_logic(feats) == []

    # Verify tenure logical validation catches impossible states
    defaults = get_default_employee_inputs(artifacts.feature_schema)
    bad = dict(defaults)
    bad["TotalWorkingYears"] = 3
    bad["YearsAtCompany"] = 5
    bad["YearsInCurrentRole"] = 6
    errs = validate_employee_form_logic(bad)
    assert len(errs) >= 2

    # Zero-tenure employee must be valid
    zero_tenure = dict(defaults)
    zero_tenure["TotalWorkingYears"] = 0
    zero_tenure["YearsAtCompany"] = 0
    zero_tenure["YearsInCurrentRole"] = 0
    zero_tenure["YearsWithCurrManager"] = 0
    zero_tenure["YearsSinceLastPromotion"] = 0
    assert validate_employee_form_logic(zero_tenure) == []


def test_individual_prediction_ui_interaction_and_persistence() -> None:
    """Simulate Load High-Risk Example -> Predict Attrition -> verify persisted output."""
    at = AppTest.from_file(
        str(config.BASE_DIR / "pages/individual_prediction.py"), default_timeout=30
    )
    at.run()
    assert not at.exception

    # Click 'Load High-Risk Example'
    high_btn = next(b for b in at.button if b.label == "Load High-Risk Example")
    high_btn.click().run()
    assert not at.exception
    assert "High-Risk Demonstration Example" in at.info[0].value

    # Click 'Predict Attrition'
    pred_btn = next(b for b in at.button if b.label == "Predict Attrition")
    pred_btn.click().run()
    assert not at.exception
    assert "last_prediction_result" in at.session_state
    saved = at.session_state["last_prediction_result"]
    assert saved["prediction"]["predicted_label"] == "Yes"
    assert saved["prediction"]["decision_threshold"] == pytest.approx(0.37)
    assert saved["shap"] is not None
    assert saved["shap"]["additivity_error"] < 1e-9

    # Click 'Load Low-Risk Example' -> 'Predict Attrition'
    low_btn = next(b for b in at.button if b.label == "Load Low-Risk Example")
    low_btn.click().run()
    assert not at.exception
    assert "Low-Risk Demonstration Example" in at.info[0].value

    pred_btn = next(b for b in at.button if b.label == "Predict Attrition")
    pred_btn.click().run()
    assert not at.exception
    low_saved = at.session_state["last_prediction_result"]
    assert low_saved["prediction"]["predicted_label"] == "No"
    assert low_saved["prediction"]["risk_level"] == "Low"

    # Click 'Reset Form' clears persisted result
    reset_btn = next(b for b in at.button if b.label == "Reset Form")
    reset_btn.click().run()
    assert not at.exception
    assert "last_prediction_result" not in at.session_state


def test_batch_sample_template_and_validation() -> None:
    artifacts = load_prediction_artifacts()
    schema = artifacts.feature_schema
    sample_bytes, template_bytes = _build_sample_and_template_csv(
        str(artifacts.metadata["run_id"]), tuple(schema["input_features"])
    )

    sample_df = pd.read_csv(io.BytesIO(sample_bytes))
    template_df = pd.read_csv(io.BytesIO(template_bytes))
    assert sample_df.shape == (6, 27)
    assert list(template_df.columns) == schema["input_features"]
    assert len(template_df) == 0

    errs, warns = inspect_batch_dataframe(sample_df, schema)
    assert errs == []
    assert warns == []

    # Missing column triggers blocking error
    errs_missing, _ = inspect_batch_dataframe(sample_df.drop(columns=["OverTime"]), schema)
    assert len(errs_missing) == 1

    # Null cell is flagged explicitly without discarding row
    with_null = sample_df.copy()
    with_null.loc[1, "MonthlyIncome"] = None
    errs_null, _ = inspect_batch_dataframe(with_null, schema)
    assert any("missing/blank" in e for e in errs_null)

    # Unseen category emits warning while allowing OneHotEncoder handling
    with_unseen = sample_df.copy()
    with_unseen.loc[0, "JobRole"] = "Chief Happiness Officer"
    errs_u, warns_u = inspect_batch_dataframe(with_unseen, schema)
    assert errs_u == []
    assert len(warns_u) == 1
