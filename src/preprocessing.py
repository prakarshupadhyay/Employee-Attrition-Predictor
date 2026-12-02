"""Leakage-safe data splitting, feature policy, and preprocessing pipelines.

All stateful transformations (imputation, scaling, one-hot encoding) are
encapsulated in scikit-learn ``ColumnTransformer`` and ``Pipeline`` objects so
that parameters are estimated exclusively from training folds.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config
from src.feature_engineering import (
    ENGINEERED_FEATURE_NAMES,
    EngineeredFeatureBuilder,
)


def encode_target(target_series: pd.Series) -> pd.Series:
    """Map binary ``Attrition`` labels ('Yes' -> 1, 'No' -> 0)."""
    if target_series.isna().any():
        missing_count = int(target_series.isna().sum())
        raise ValueError(
            f"Target column '{config.TARGET_COLUMN}' contains {missing_count} missing value(s)."
        )

    as_str = target_series.astype(str).str.strip()
    unexpected = sorted(set(as_str.unique()) - set(config.TARGET_MAPPING.keys()))
    if unexpected:
        raise ValueError(
            f"Unexpected target value(s): {unexpected}. "
            f"Expected only {list(config.TARGET_MAPPING.keys())}."
        )

    return as_str.map(config.TARGET_MAPPING).astype(int)


def get_feature_exclusion_policy(include_sensitive: bool = False) -> dict[str, Any]:
    """Document included/excluded columns and the academic rationale."""
    excluded_always = list(config.EXCLUDED_ALWAYS_COLUMNS)
    excluded_sensitive = (
        [] if include_sensitive else list(config.SENSITIVE_DEMOGRAPHIC_COLUMNS)
    )
    return {
        "target_column": config.TARGET_COLUMN,
        "target_mapping": config.TARGET_MAPPING,
        "excluded_non_predictive": excluded_always,
        "excluded_sensitive_demographics": excluded_sensitive,
        "include_sensitive_in_model": include_sensitive,
        "rationale": (
            "EmployeeNumber is a unique row identifier; EmployeeCount, StandardHours, "
            "and Over18 are constant across all rows. Gender, Age, and MaritalStatus "
            "are excluded from the primary predictive feature set because they are "
            "sensitive personal attributes in employment contexts and are reserved for "
            "descriptive EDA and fairness evaluation. Excluding them does not by "
            "itself guarantee fairness because correlated proxy attributes remain."
        ),
    }


def get_model_feature_columns(
    dataframe: pd.DataFrame,
    include_sensitive: bool = False,
) -> list[str]:
    """Return ordered list of predictor columns allowed for modeling."""
    excluded = set(config.EXCLUDED_ALWAYS_COLUMNS) | {config.TARGET_COLUMN}
    if not include_sensitive:
        excluded |= set(config.SENSITIVE_DEMOGRAPHIC_COLUMNS)
    return [col for col in dataframe.columns if col not in excluded]


def split_features_and_target(
    dataframe: pd.DataFrame,
    include_sensitive: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate modeling predictor columns ``X`` and binary target ``y``."""
    if config.TARGET_COLUMN not in dataframe.columns:
        raise ValueError(f"Target column '{config.TARGET_COLUMN}' is missing.")
    feature_cols = get_model_feature_columns(
        dataframe, include_sensitive=include_sensitive
    )
    X = dataframe[feature_cols].copy()
    y = encode_target(dataframe[config.TARGET_COLUMN])
    return X, y


def create_stratified_split(
    dataframe: pd.DataFrame,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split raw dataframe into stratified train and held-out test partitions."""
    y = encode_target(dataframe[config.TARGET_COLUMN])
    train_idx, test_idx = train_test_split(
        dataframe.index.to_numpy(),
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    train_df = dataframe.loc[train_idx].copy()
    test_df = dataframe.loc[test_idx].copy()

    y_train = y.loc[train_idx]
    y_test = y.loc[test_idx]

    manifest = {
        "random_state": int(random_state),
        "test_size": float(test_size),
        "total_records": int(len(dataframe)),
        "train_records": int(len(train_df)),
        "test_records": int(len(test_df)),
        "train_distribution": {
            "yes_1": int((y_train == 1).sum()),
            "no_0": int((y_train == 0).sum()),
            "attrition_rate_pct": round(float(y_train.mean() * 100), 2),
        },
        "test_distribution": {
            "yes_1": int((y_test == 1).sum()),
            "no_0": int((y_test == 0).sum()),
            "attrition_rate_pct": round(float(y_test.mean() * 100), 2),
        },
        "train_indices": [int(i) for i in train_idx],
        "test_indices": [int(i) for i in test_idx],
    }
    return train_df, test_df, manifest


def save_split_manifest(
    manifest: dict[str, Any],
    output_path: Path = config.SPLIT_MANIFEST_PATH,
) -> Path:
    """Persist the stratified split manifest so partitions are auditable."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return output_path


def classify_modeling_columns(
    X: pd.DataFrame,
    include_engineered: bool = False,
) -> dict[str, list[str]]:
    """Split modeling columns into numerical (continuous + ordinal) and nominal categorical."""
    all_cols = list(X.columns)
    numeric_cols = [
        col for col in all_cols if pd.api.types.is_numeric_dtype(X[col])
    ]
    if include_engineered:
        for eng_col in ENGINEERED_FEATURE_NAMES:
            if eng_col not in numeric_cols:
                numeric_cols.append(eng_col)

    ordinal_cols = [
        col for col in numeric_cols if col in config.ORDINAL_FEATURE_SCALES
    ]
    continuous_cols = [col for col in numeric_cols if col not in ordinal_cols]
    categorical_cols = [col for col in all_cols if col not in numeric_cols]

    return {
        "numeric_features": numeric_cols,
        "continuous_features": continuous_cols,
        "ordinal_features": ordinal_cols,
        "categorical_features": categorical_cols,
    }


def build_preprocessor(
    X_sample: pd.DataFrame,
    scale_numeric: bool = True,
    include_engineered: bool = False,
) -> Pipeline:
    """Create a scikit-learn preprocessing Pipeline without fitting it.

    - Numerical & ordinal features: median imputation, plus StandardScaler when
      ``scale_numeric=True`` (for Logistic Regression and KNN).
    - Categorical features: most-frequent imputation followed by
      ``OneHotEncoder(handle_unknown="ignore", sparse_output=False)``.
    """
    col_groups = classify_modeling_columns(
        X_sample, include_engineered=include_engineered
    )
    numeric_features = col_groups["numeric_features"]
    categorical_features = col_groups["categorical_features"]

    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return Pipeline(
        steps=[
            ("feature_engineering", EngineeredFeatureBuilder(enabled=include_engineered)),
            ("column_transformer", column_transformer),
        ]
    )


def get_transformed_feature_names(fitted_preprocessor: Pipeline) -> list[str]:
    """Extract clean output feature names from a fitted preprocessing Pipeline."""
    ct = fitted_preprocessor.named_steps["column_transformer"]
    raw_names = ct.get_feature_names_out()
    return [str(name) for name in raw_names]


def map_transformed_to_original_feature(
    transformed_name: str,
    original_columns: list[str],
) -> str:
    """Map a ColumnTransformer output name (e.g. 'cat__JobRole_Sales') back to its source."""
    stripped = transformed_name
    for prefix in ("num__", "cat__"):
        if stripped.startswith(prefix):
            stripped = stripped[len(prefix) :]
            break

    # Exact match covers numeric, ordinal, and engineered features
    if stripped in original_columns or stripped in ENGINEERED_FEATURE_NAMES:
        return stripped

    # Prefix match for OneHotEncoded categorical features (<col>_<category>)
    for col in sorted(original_columns, key=len, reverse=True):
        if stripped.startswith(f"{col}_"):
            return col
    return stripped
