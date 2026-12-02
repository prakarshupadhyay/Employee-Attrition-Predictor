"""Automated tests for Phase 2 preprocessing, feature engineering, splitting, and metrics."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import config
from src.data_loader import load_dataset
from src.evaluate import compute_classification_metrics
from src.feature_engineering import EngineeredFeatureBuilder, add_engineered_features
from src.preprocessing import (
    build_preprocessor,
    create_stratified_split,
    encode_target,
    get_model_feature_columns,
    split_features_and_target,
)


def _synthetic_hr_df(n_rows: int = 40) -> pd.DataFrame:
    """Build a small deterministic HR-like DataFrame for fast unit tests."""
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "Age": rng.integers(22, 58, size=n_rows),
            "Attrition": ["Yes" if i % 4 == 0 else "No" for i in range(n_rows)],
            "BusinessTravel": rng.choice(["Travel_Rarely", "Travel_Frequently"], size=n_rows),
            "DailyRate": rng.integers(200, 1400, size=n_rows),
            "Department": rng.choice(["Sales", "Research & Development"], size=n_rows),
            "DistanceFromHome": rng.integers(1, 25, size=n_rows),
            "Education": rng.integers(1, 5, size=n_rows),
            "EducationField": rng.choice(["Life Sciences", "Medical", "Marketing"], size=n_rows),
            "EmployeeCount": np.ones(n_rows, dtype=int),
            "EmployeeNumber": np.arange(1, n_rows + 1),
            "EnvironmentSatisfaction": rng.integers(1, 5, size=n_rows),
            "Gender": rng.choice(["Female", "Male"], size=n_rows),
            "HourlyRate": rng.integers(30, 100, size=n_rows),
            "JobInvolvement": rng.integers(1, 5, size=n_rows),
            "JobLevel": rng.integers(1, 5, size=n_rows),
            "JobRole": rng.choice(["Sales Executive", "Research Scientist"], size=n_rows),
            "JobSatisfaction": rng.integers(1, 5, size=n_rows),
            "MaritalStatus": rng.choice(["Single", "Married"], size=n_rows),
            "MonthlyIncome": rng.integers(2500, 15000, size=n_rows),
            "MonthlyRate": rng.integers(3000, 25000, size=n_rows),
            "NumCompaniesWorked": rng.integers(0, 8, size=n_rows),
            "Over18": ["Y"] * n_rows,
            "OverTime": ["Yes" if i % 3 == 0 else "No" for i in range(n_rows)],
            "PercentSalaryHike": rng.integers(11, 22, size=n_rows),
            "PerformanceRating": rng.choice([3, 4], size=n_rows),
            "RelationshipSatisfaction": rng.integers(1, 5, size=n_rows),
            "StandardHours": np.full(n_rows, 80, dtype=int),
            "StockOptionLevel": rng.integers(0, 4, size=n_rows),
            "TotalWorkingYears": rng.integers(0, 20, size=n_rows),
            "TrainingTimesLastYear": rng.integers(0, 6, size=n_rows),
            "WorkLifeBalance": rng.integers(1, 5, size=n_rows),
            "YearsAtCompany": rng.integers(0, 12, size=n_rows),
            "YearsInCurrentRole": rng.integers(0, 8, size=n_rows),
            "YearsSinceLastPromotion": rng.integers(0, 5, size=n_rows),
            "YearsWithCurrManager": rng.integers(0, 8, size=n_rows),
        }
    )


def test_reproducible_stratified_split_on_canonical_dataset() -> None:
    df = load_dataset()
    train_1, test_1, man_1 = create_stratified_split(df)
    train_2, test_2, man_2 = create_stratified_split(df)

    assert len(train_1) == 1176
    assert len(test_1) == 294
    assert man_1["train_indices"] == man_2["train_indices"]
    assert man_1["test_indices"] == man_2["test_indices"]
    assert set(train_1.index).isdisjoint(set(test_1.index))
    assert man_1["train_distribution"]["yes_1"] == 190
    assert man_1["test_distribution"]["yes_1"] == 47


def test_target_encoding_valid_and_invalid() -> None:
    encoded = encode_target(pd.Series(["Yes", "No", "Yes"]))
    assert encoded.tolist() == [1, 0, 1]

    with pytest.raises(ValueError):
        encode_target(pd.Series(["Yes", "Unknown"]))

    with pytest.raises(ValueError):
        encode_target(pd.Series(["Yes", None]))


def test_exclusion_of_identifiers_constants_and_sensitive_columns() -> None:
    df = _synthetic_hr_df(12)
    cols_primary = get_model_feature_columns(df, include_sensitive=False)
    for excluded in ("EmployeeNumber", "EmployeeCount", "StandardHours", "Over18", "Gender", "Age", "MaritalStatus", "Attrition"):
        assert excluded not in cols_primary
    assert len(cols_primary) == 27

    cols_with_sensitive = get_model_feature_columns(df, include_sensitive=True)
    assert len(cols_with_sensitive) == 30


def test_feature_engineering_and_zero_division_guard() -> None:
    df = _synthetic_hr_df(6)
    df.loc[0, "TotalWorkingYears"] = 0
    df.loc[0, "YearsAtCompany"] = 0
    df.loc[1, "YearsAtCompany"] = 5
    df.loc[1, "TotalWorkingYears"] = 10
    df.loc[1, "YearsSinceLastPromotion"] = 2

    out = add_engineered_features(df)
    assert out.loc[0, "TenureToTotalExperienceRatio"] == 0.0
    assert out.loc[0, "PromotionStagnationRatio"] == 0.0
    assert out.loc[0, "RoleDurationRatio"] == 0.0
    assert out.loc[0, "ManagerDurationRatio"] == 0.0
    assert out.loc[1, "TenureToTotalExperienceRatio"] == pytest.approx(0.5)
    assert out.loc[1, "PromotionStagnationRatio"] == pytest.approx(0.4)

    builder = EngineeredFeatureBuilder(enabled=True)
    transformed = builder.fit_transform(df)
    assert "TenureToTotalExperienceRatio" in transformed.columns


def test_preprocessing_scaling_encoding_and_unknown_categories() -> None:
    df = _synthetic_hr_df(32)
    X, y = split_features_and_target(df, include_sensitive=False)
    X_train, X_test = X.iloc[:24].copy(), X.iloc[24:].copy()

    pre_scaled = build_preprocessor(X_train, scale_numeric=True, include_engineered=False)
    with pytest.raises(NotFittedError):
        pre_scaled.transform(X_test)

    Xt_train = pre_scaled.fit_transform(X_train, y.iloc[:24])
    assert Xt_train.shape[0] == 24
    assert not np.isnan(Xt_train).any()

    # Unknown category at inference time must not crash OneHotEncoder
    X_unknown = X_test.copy()
    X_unknown.iloc[0, X_unknown.columns.get_loc("JobRole")] = "Unseen Executive Role"
    Xt_unknown = pre_scaled.transform(X_unknown)
    assert Xt_unknown.shape[1] == Xt_train.shape[1]
    assert not np.isnan(Xt_unknown).any()


def test_train_test_leakage_prevention_in_scaler() -> None:
    df = _synthetic_hr_df(24)
    X, y = split_features_and_target(df, include_sensitive=False)
    X_train = X.iloc[:16].copy()
    X_test = X.iloc[16:].copy()
    X_test.iloc[0, X_test.columns.get_loc("MonthlyIncome")] = 9999999

    pre = build_preprocessor(X_train, scale_numeric=True, include_engineered=False)
    pre.fit(X_train, y.iloc[:16])

    ct = pre.named_steps["column_transformer"]
    scaler = ct.named_transformers_["num"].named_steps["scaler"]
    income_idx = list(ct.transformers_[0][2]).index("MonthlyIncome")
    # Mean learned by scaler must equal training mean, unaffected by test outlier
    assert scaler.mean_[income_idx] == pytest.approx(float(X_train["MonthlyIncome"].mean()))


def test_pipeline_training_metric_calculation_and_serialization(tmp_path: Path) -> None:
    df = _synthetic_hr_df(40)
    X, y = split_features_and_target(df, include_sensitive=False)
    pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X, scale_numeric=True)),
            ("classifier", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )
    pipe.fit(X.iloc[:30], y.iloc[:30])
    probs = pipe.predict_proba(X.iloc[30:])[:, 1]
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    metrics = compute_classification_metrics(y.iloc[30:], probs, threshold=0.35)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["average_precision"] <= 1.0
    assert metrics["tp"] + metrics["tn"] + metrics["fp"] + metrics["fn"] == 10

    artifact = tmp_path / "model.joblib"
    joblib.dump(pipe, artifact)
    reloaded = joblib.load(artifact)
    np.testing.assert_allclose(probs, reloaded.predict_proba(X.iloc[30:])[:, 1], atol=1e-12)
