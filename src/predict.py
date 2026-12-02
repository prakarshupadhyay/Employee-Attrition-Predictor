"""Reusable single and batch attrition prediction engine for AttritionAI.

Loads locally generated, trusted model artifacts saved by ``src.train``,
validates incoming employee feature records without silently inventing missing
columns, applies the saved decision threshold, and attaches illustrative
presentation risk bands.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

import config


class PredictionError(Exception):
    """Base exception for inference and artifact loading errors."""


class ModelNotAvailableError(PredictionError, FileNotFoundError):
    """Raised when trained model artifacts have not been generated yet."""


class PredictionInputError(PredictionError, ValueError):
    """Raised when prediction inputs are empty, malformed, or missing columns."""


@dataclass(frozen=True)
class LoadedArtifacts:
    """Container for the frozen inference pipeline and its metadata."""

    model: Any
    metadata: dict[str, Any]
    feature_schema: dict[str, Any]
    threshold_info: dict[str, Any]


def classify_risk_band(probability: float) -> str:
    """Map an attrition probability to an illustrative presentation risk band.

    Note:
        Risk bands (Low < 0.30, Moderate 0.30-<0.60, High >= 0.60) are strictly
        illustrative UI bands and are separate from the optimized binary
        classification threshold.
    """
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"Probability must be between 0.0 and 1.0, got {probability}.")
    if probability < config.RISK_BANDS["low_max"]:
        return config.RISK_BANDS["labels"]["low"]
    if probability < config.RISK_BANDS["moderate_max"]:
        return config.RISK_BANDS["labels"]["moderate"]
    return config.RISK_BANDS["labels"]["high"]


def load_prediction_artifacts(
    model_path: Path = config.BEST_MODEL_PATH,
    metadata_path: Path = config.MODEL_METADATA_PATH,
    schema_path: Path = config.FEATURE_SCHEMA_PATH,
    threshold_path: Path = config.DECISION_THRESHOLD_PATH,
) -> LoadedArtifacts:
    """Load the persisted Joblib pipeline and accompanying JSON schemas."""
    required_files = [model_path, metadata_path, schema_path, threshold_path]
    missing = [str(p) for p in required_files if not Path(p).exists()]
    if missing:
        raise ModelNotAvailableError(
            "Trained model artifacts are unavailable. Missing file(s): "
            f"{missing}. Run 'python -m src.train' to generate model artifacts."
        )

    model = joblib.load(model_path)
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    feature_schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    threshold_info = json.loads(Path(threshold_path).read_text(encoding="utf-8"))
    return LoadedArtifacts(
        model=model,
        metadata=metadata,
        feature_schema=feature_schema,
        threshold_info=threshold_info,
    )


def validate_prediction_dataframe(
    dataframe: pd.DataFrame,
    feature_schema: dict[str, Any],
    allow_null_values: bool = True,
) -> pd.DataFrame:
    """Validate and coerce an input DataFrame against the expected model schema.

    Raises:
        PredictionInputError: If the DataFrame is empty, missing required model
            columns, contains invalid/non-numeric values in numeric columns, or
            violates non-null requirements.
    """
    if not isinstance(dataframe, pd.DataFrame):
        raise PredictionInputError("Prediction input must be a pandas DataFrame.")

    if dataframe.empty:
        raise PredictionInputError("Prediction input contains 0 rows.")

    expected_cols: list[str] = list(feature_schema["input_features"])
    missing_cols = [col for col in expected_cols if col not in dataframe.columns]
    if missing_cols:
        raise PredictionInputError(
            f"Missing required feature column(s): {missing_cols}"
        )

    aligned = dataframe[expected_cols].copy()
    numeric_cols = [
        col for col in feature_schema["numeric_features"] if col in expected_cols
    ]
    categorical_cols = [
        col for col in feature_schema["categorical_features"] if col in expected_cols
    ]

    for col in numeric_cols:
        series = aligned[col]
        if not allow_null_values and series.isna().any():
            raise PredictionInputError(
                f"Numeric feature '{col}' contains missing/null value(s)."
            )
        try:
            coerced = pd.to_numeric(series, errors="raise")
        except (TypeError, ValueError) as exc:
            raise PredictionInputError(
                f"Invalid numerical value(s) in column '{col}': {exc}"
            ) from exc

        arr = coerced.to_numpy(dtype=float)
        if np.isinf(arr).any():
            raise PredictionInputError(
                f"Numeric feature '{col}' contains infinite value(s)."
            )
        aligned[col] = coerced

    for col in categorical_cols:
        if not allow_null_values and aligned[col].isna().any():
            raise PredictionInputError(
                f"Categorical feature '{col}' contains missing/null value(s)."
            )
        # Preserve NaN for pipeline imputation if allowed, otherwise stringify cleanly
        aligned[col] = aligned[col].where(
            aligned[col].isna(), aligned[col].astype(str).str.strip()
        )

    return aligned


def predict_single(
    employee_data: dict[str, Any],
    artifacts: LoadedArtifacts | None = None,
    threshold_override: float | None = None,
) -> dict[str, Any]:
    """Predict attrition probability, class, and risk band for one employee record."""
    if not isinstance(employee_data, dict) or not employee_data:
        raise PredictionInputError(
            "Single-employee input must be a non-empty dictionary of feature values."
        )

    loaded = artifacts or load_prediction_artifacts()
    raw_df = pd.DataFrame([employee_data])
    validated_df = validate_prediction_dataframe(
        raw_df, loaded.feature_schema, allow_null_values=False
    )

    threshold = (
        float(threshold_override)
        if threshold_override is not None
        else float(loaded.threshold_info["optimized_threshold"])
    )
    prob_yes = float(loaded.model.predict_proba(validated_df)[0, 1])
    prob_yes = float(np.clip(prob_yes, 0.0, 1.0))
    prob_no = float(1.0 - prob_yes)
    pred_class = int(prob_yes >= threshold)
    pred_label = config.POSITIVE_CLASS if pred_class == 1 else config.NEGATIVE_CLASS

    return {
        "predicted_class": pred_class,
        "predicted_label": pred_label,
        "attrition_probability": round(prob_yes, 4),
        "retention_probability": round(prob_no, 4),
        "decision_threshold": round(threshold, 4),
        "risk_level": classify_risk_band(prob_yes),
        "model_name": str(loaded.metadata["selected_algorithm"]),
    }


def predict_batch(
    data_or_path: pd.DataFrame | str | Path,
    artifacts: LoadedArtifacts | None = None,
    threshold_override: float | None = None,
) -> pd.DataFrame:
    """Run batch attrition predictions while preserving input row order and index."""
    loaded = artifacts or load_prediction_artifacts()

    if isinstance(data_or_path, (str, Path)):
        csv_path = Path(data_or_path)
        if not csv_path.exists() or not csv_path.is_file():
            raise PredictionInputError(f"Batch CSV file not found: {csv_path}")
        if csv_path.stat().st_size == 0:
            raise PredictionInputError(f"Batch CSV file is empty: {csv_path}")
        try:
            input_df = pd.read_csv(csv_path, encoding="utf-8-sig")
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
            raise PredictionInputError(
                f"Failed to parse batch CSV '{csv_path}': {exc}"
            ) from exc
    elif isinstance(data_or_path, pd.DataFrame):
        input_df = data_or_path.copy()
    else:
        raise PredictionInputError(
            "predict_batch accepts a pandas DataFrame or path to a CSV file."
        )

    validated_df = validate_prediction_dataframe(
        input_df, loaded.feature_schema, allow_null_values=True
    )

    threshold = (
        float(threshold_override)
        if threshold_override is not None
        else float(loaded.threshold_info["optimized_threshold"])
    )
    probs_yes = np.clip(loaded.model.predict_proba(validated_df)[:, 1], 0.0, 1.0)
    probs_no = 1.0 - probs_yes
    pred_classes = (probs_yes >= threshold).astype(int)
    pred_labels = [
        config.POSITIVE_CLASS if c == 1 else config.NEGATIVE_CLASS for c in pred_classes
    ]
    risk_levels = [classify_risk_band(float(p)) for p in probs_yes]

    output_df = input_df.copy()
    output_df["predicted_class"] = pred_classes
    output_df["predicted_label"] = pred_labels
    output_df["attrition_probability"] = np.round(probs_yes, 4)
    output_df["retention_probability"] = np.round(probs_no, 4)
    output_df["decision_threshold"] = round(threshold, 4)
    output_df["risk_level"] = risk_levels
    output_df["model_name"] = str(loaded.metadata["selected_algorithm"])
    return output_df


def run_heldout_demo(n_samples: int = 5) -> None:
    """Demonstrate single and batch predictions on held-out test rows."""
    artifacts = load_prediction_artifacts()
    split_manifest = json.loads(
        config.SPLIT_MANIFEST_PATH.read_text(encoding="utf-8")
    )
    raw_df = pd.read_csv(config.RAW_DATASET_PATH, encoding="utf-8-sig")
    test_indices = split_manifest["test_indices"][:n_samples]
    sample_df = raw_df.loc[test_indices].copy()

    input_cols = artifacts.feature_schema["input_features"]
    first_row = sample_df.iloc[0]
    single_payload = {col: first_row[col] for col in input_cols}
    single_result = predict_single(single_payload, artifacts=artifacts)

    print("=== Single Employee Held-Out Prediction Demo ===")
    print(f"Actual Attrition (held-out index {test_indices[0]}): {first_row['Attrition']}")
    print(json.dumps(single_result, indent=2))

    batch_result = predict_batch(sample_df[input_cols], artifacts=artifacts)
    batch_result["actual_attrition"] = sample_df["Attrition"].values
    print("\n=== Batch Held-Out Prediction Demo ===")
    print(
        batch_result[
            [
                "Department",
                "JobRole",
                "OverTime",
                "actual_attrition",
                "predicted_label",
                "attrition_probability",
                "risk_level",
            ]
        ].to_string(index=True)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AttritionAI Prediction Engine CLI")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run single and batch demonstration predictions on held-out test records.",
    )
    args = parser.parse_args()
    if args.demo:
        run_heldout_demo()
    else:
        artifacts = load_prediction_artifacts()
        print(
            f"Loaded model '{artifacts.metadata['selected_algorithm']}' "
            f"(threshold={artifacts.threshold_info['optimized_threshold']:.2f})"
        )
