"""Dataset schema, quality, and statistical validation for AttritionAI.

Every metric produced by this module is computed directly from the loaded
DataFrame so that audit reports and UI metrics strictly reflect observed data
without hardcoded assumptions or synthetic modifications.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

import config


def detect_constant_columns(dataframe: pd.DataFrame) -> list[dict[str, Any]]:
    """Identify columns that contain at most one unique value across all rows."""
    constant_cols: list[dict[str, Any]] = []
    for col in dataframe.columns:
        unique_values = dataframe[col].dropna().unique().tolist()
        if dataframe[col].nunique(dropna=False) <= 1:
            sample_val = unique_values[0] if unique_values else None
            if hasattr(sample_val, "item"):
                sample_val = sample_val.item()
            constant_cols.append(
                {
                    "column": col,
                    "constant_value": sample_val,
                    "nunique_including_na": int(dataframe[col].nunique(dropna=False)),
                }
            )
    return constant_cols


def validate_required_columns(
    dataframe: pd.DataFrame,
    required_columns: tuple[str, ...] = config.REQUIRED_COLUMNS,
) -> list[str]:
    """Return a list of required columns that are missing from the DataFrame."""
    existing = set(dataframe.columns)
    return [col for col in required_columns if col not in existing]


def validate_target_column(
    dataframe: pd.DataFrame,
    target_column: str = config.TARGET_COLUMN,
    allowed_values: tuple[str, ...] = config.ALLOWED_TARGET_VALUES,
) -> dict[str, Any]:
    """Validate target column presence, class counts, percentages, and imbalance."""
    if target_column not in dataframe.columns:
        return {
            "present": False,
            "target_column": target_column,
            "is_valid": False,
            "unexpected_values": [],
            "missing_count": None,
            "class_counts": {},
            "class_percentages": {},
            "yes_count": 0,
            "no_count": 0,
            "attrition_rate_pct": 0.0,
            "retained_rate_pct": 0.0,
            "imbalance_ratio_majority_to_minority": None,
            "error": f"Target column '{target_column}' is missing from the dataset.",
        }

    series = dataframe[target_column]
    missing_count = int(series.isna().sum())
    non_null = series.dropna().astype(str)
    value_counts = non_null.value_counts().to_dict()
    total_non_null = int(len(non_null))

    unexpected_values = sorted(
        [val for val in value_counts if val not in allowed_values]
    )

    yes_count = int(value_counts.get(config.POSITIVE_CLASS, 0))
    no_count = int(value_counts.get(config.NEGATIVE_CLASS, 0))

    total_rows = int(len(dataframe))
    attrition_pct = round((yes_count / total_rows) * 100, 2) if total_rows else 0.0
    retained_pct = round((no_count / total_rows) * 100, 2) if total_rows else 0.0

    class_percentages = {
        cls: round((count / total_non_null) * 100, 2) if total_non_null else 0.0
        for cls, count in value_counts.items()
    }

    imbalance_ratio = None
    if yes_count > 0 and no_count > 0:
        majority = max(yes_count, no_count)
        minority = min(yes_count, no_count)
        imbalance_ratio = round(majority / minority, 2)

    is_valid = (
        missing_count == 0
        and len(unexpected_values) == 0
        and yes_count > 0
        and no_count > 0
    )

    error_msg = None
    if missing_count > 0:
        error_msg = f"Target column '{target_column}' contains {missing_count} missing values."
    elif unexpected_values:
        error_msg = (
            f"Target column '{target_column}' contains unexpected values: "
            f"{unexpected_values}. Expected only {list(allowed_values)}."
        )
    elif yes_count == 0 or no_count == 0:
        error_msg = (
            f"Target column '{target_column}' must contain both "
            f"'{config.POSITIVE_CLASS}' and '{config.NEGATIVE_CLASS}' classes."
        )

    return {
        "present": True,
        "target_column": target_column,
        "is_valid": is_valid,
        "unexpected_values": unexpected_values,
        "missing_count": missing_count,
        "class_counts": {str(k): int(v) for k, v in value_counts.items()},
        "class_percentages": class_percentages,
        "yes_count": yes_count,
        "no_count": no_count,
        "attrition_rate_pct": attrition_pct,
        "retained_rate_pct": retained_pct,
        "imbalance_ratio_majority_to_minority": imbalance_ratio,
        "error": error_msg,
    }


def classify_features(
    dataframe: pd.DataFrame,
    target_column: str = config.TARGET_COLUMN,
) -> dict[str, list[str]]:
    """Categorize predictor columns into numerical, categorical, binary, and ordinal.

    Note:
        Binary features are predictor columns with exactly 2 unique non-null values.
        Ordinal features are identified from ``config.ORDINAL_FEATURE_SCALES`` as
        documented in the IBM HR dataset specification (while also stored as
        integers in the CSV).
    """
    predictor_cols = [col for col in dataframe.columns if col != target_column]
    numerical_features = [
        col
        for col in predictor_cols
        if pd.api.types.is_numeric_dtype(dataframe[col])
    ]
    categorical_features = [
        col for col in predictor_cols if col not in numerical_features
    ]
    binary_features = [
        col for col in predictor_cols if dataframe[col].nunique(dropna=True) == 2
    ]
    ordinal_features = [
        col for col in predictor_cols if col in config.ORDINAL_FEATURE_SCALES
    ]

    return {
        "predictor_columns": predictor_cols,
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "binary_features": binary_features,
        "ordinal_features": ordinal_features,
    }


def inspect_key_columns(
    dataframe: pd.DataFrame,
    columns_to_inspect: tuple[str, ...] = config.KEY_INSPECTION_COLUMNS,
) -> dict[str, dict[str, Any]]:
    """Compute concise summary statistics for key IBM HR dataset columns."""
    inspection: dict[str, dict[str, Any]] = {}
    for col in columns_to_inspect:
        if col not in dataframe.columns:
            inspection[col] = {"present": False}
            continue

        series = dataframe[col]
        info: dict[str, Any] = {
            "present": True,
            "dtype": str(series.dtype),
            "missing_count": int(series.isna().sum()),
            "unique_count": int(series.nunique(dropna=True)),
        }

        if pd.api.types.is_numeric_dtype(series):
            non_na = series.dropna()
            if not non_na.empty:
                info["min"] = (
                    non_na.min().item()
                    if hasattr(non_na.min(), "item")
                    else non_na.min()
                )
                info["max"] = (
                    non_na.max().item()
                    if hasattr(non_na.max(), "item")
                    else non_na.max()
                )
                info["mean"] = round(float(non_na.mean()), 2)
        else:
            top_counts = series.dropna().astype(str).value_counts().head(5).to_dict()
            info["top_values"] = {str(k): int(v) for k, v in top_counts.items()}

        inspection[col] = info
    return inspection


def validate_dataset(
    dataframe: pd.DataFrame,
    file_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full structural, statistical, and schema validation on the dataset."""
    rows, cols = dataframe.shape
    target_present = config.TARGET_COLUMN in dataframe.columns
    predictor_count = cols - 1 if target_present else cols

    missing_by_column = {
        col: int(count)
        for col, count in dataframe.isna().sum().items()
        if int(count) > 0
    }
    total_missing_cells = int(dataframe.isna().sum().sum())
    duplicate_rows = int(dataframe.duplicated().sum())

    constant_columns = detect_constant_columns(dataframe)
    constant_column_names = [item["column"] for item in constant_columns]

    identifier_checks: dict[str, Any] = {}
    for id_col in config.IDENTIFIER_COLUMNS:
        if id_col in dataframe.columns:
            unique_ids = int(dataframe[id_col].nunique(dropna=True))
            identifier_checks[id_col] = {
                "present": True,
                "unique_count": unique_ids,
                "is_unique_across_all_rows": unique_ids == rows,
            }
        else:
            identifier_checks[id_col] = {"present": False}

    missing_required = validate_required_columns(dataframe)
    target_summary = validate_target_column(dataframe)
    feature_groups = classify_features(dataframe)
    key_columns = inspect_key_columns(dataframe)

    dtypes_map = {col: str(dtype) for col, dtype in dataframe.dtypes.items()}

    errors: list[str] = []
    warnings: list[str] = []

    if missing_required:
        errors.append(f"Missing required columns: {missing_required}")

    if not target_summary["is_valid"] and target_summary["error"]:
        errors.append(str(target_summary["error"]))

    if total_missing_cells > 0:
        warnings.append(
            f"Dataset contains {total_missing_cells} missing cell(s) across "
            f"{len(missing_by_column)} column(s)."
        )

    if duplicate_rows > 0:
        warnings.append(f"Dataset contains {duplicate_rows} exact duplicate row(s).")

    if constant_column_names:
        warnings.append(
            "Constant-value columns carry zero predictive variance and should be "
            f"dropped inside preprocessing pipelines: {constant_column_names}"
        )

    present_identifiers = [
        col for col, details in identifier_checks.items() if details.get("present")
    ]
    if present_identifiers:
        warnings.append(
            "Unique identifier columns carry no generalizable signal and should be "
            f"excluded from model features: {present_identifiers}"
        )

    # Compare observed stats against documented IBM reference expectations
    ref = config.IBM_REFERENCE_EXPECTATIONS
    deviations: list[str] = []
    if rows != ref["expected_rows"]:
        deviations.append(f"Row count is {rows} (expected {ref['expected_rows']}).")
    if cols != ref["expected_columns"]:
        deviations.append(f"Column count is {cols} (expected {ref['expected_columns']}).")
    if target_summary["yes_count"] != ref["expected_target_yes"]:
        deviations.append(
            f"Attrition=Yes count is {target_summary['yes_count']} "
            f"(expected {ref['expected_target_yes']})."
        )
    if target_summary["no_count"] != ref["expected_target_no"]:
        deviations.append(
            f"Attrition=No count is {target_summary['no_count']} "
            f"(expected {ref['expected_target_no']})."
        )

    is_valid = len(errors) == 0

    return {
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "is_valid": is_valid,
        "errors": errors,
        "warnings": warnings,
        "file_metadata": file_metadata or {},
        "dimensions": {
            "total_records": int(rows),
            "total_columns": int(cols),
            "predictor_column_count": int(predictor_count),
            "target_column": config.TARGET_COLUMN if target_present else None,
        },
        "data_quality": {
            "total_missing_cells": total_missing_cells,
            "missing_values_by_column": missing_by_column,
            "duplicate_rows": duplicate_rows,
            "constant_columns": constant_columns,
            "identifier_checks": identifier_checks,
        },
        "schema": {
            "column_names": list(dataframe.columns),
            "dtypes": dtypes_map,
            "feature_groups": feature_groups,
            "ordinal_scales_reference": {
                col: config.ORDINAL_FEATURE_SCALES[col]
                for col in feature_groups["ordinal_features"]
            },
        },
        "target_distribution": target_summary,
        "key_column_inspection": key_columns,
        "reference_comparison": {
            "expected": ref,
            "matches_ibm_reference": len(deviations) == 0,
            "deviations": deviations,
        },
        "preprocessing_recommendations": {
            "drop_constant_columns": constant_column_names,
            "drop_identifier_columns": present_identifiers,
            "requires_categorical_encoding": feature_groups["categorical_features"],
            "requires_imbalance_aware_evaluation": (
                target_summary["attrition_rate_pct"] < 30.0
                if target_summary["present"]
                else False
            ),
            "notes": (
                "Apply all column drops, encoding, and scaling inside a scikit-learn "
                "Pipeline/ColumnTransformer fitted only on training folds after a "
                "stratified train-test split."
            ),
        },
    }


def format_validation_markdown(report: dict[str, Any]) -> str:
    """Render a clean academic Markdown validation report from computed metrics."""
    meta = report.get("file_metadata", {})
    dims = report["dimensions"]
    qual = report["data_quality"]
    target = report["target_distribution"]
    groups = report["schema"]["feature_groups"]
    ref = report["reference_comparison"]
    recs = report["preprocessing_recommendations"]

    const_cols = qual["constant_columns"]
    const_list = (
        ", ".join(f"`{c['column']}` (= `{c['constant_value']}`)" for c in const_cols)
        if const_cols
        else "None"
    )

    lines = [
        "# Dataset Validation Report — AttritionAI (Project ID: 104)",
        "",
        f"- **Generated (UTC):** `{report['validated_at_utc']}`",
        f"- **Validation Status:** `{'PASSED' if report['is_valid'] else 'FAILED'}`",
        "",
        "## 1. Observed File Metadata",
        "",
        f"- **Filename:** `{meta.get('filename', 'N/A')}`",
        f"- **Relative Path:** `{meta.get('relative_path', 'N/A')}`",
        f"- **File Size:** `{meta.get('file_size_bytes', 'N/A')} bytes`",
        f"- **SHA-256 Hash:** `{meta.get('sha256', 'N/A')}`",
        "",
        "## 2. Observed Dimensions & Quality Summary",
        "",
        "| Metric | Observed Value |",
        "|---|---|",
        f"| Total Employee Records | {dims['total_records']:,} |",
        f"| Total Columns | {dims['total_columns']} |",
        f"| Predictor Feature Count | {dims['predictor_column_count']} |",
        f"| Target Column | `{dims['target_column']}` |",
        f"| Total Missing Cells | {qual['total_missing_cells']} |",
        f"| Exact Duplicate Rows | {qual['duplicate_rows']} |",
        f"| Constant Columns | {const_list} |",
        "",
        "## 3. Observed Target Distribution (`Attrition`)",
        "",
        "| Class | Count | Percentage |",
        "|---|---:|---:|",
        f"| `Yes` (Employee Left) | {target['yes_count']:,} | {target['attrition_rate_pct']:.2f}% |",
        f"| `No` (Employee Retained) | {target['no_count']:,} | {target['retained_rate_pct']:.2f}% |",
        "",
        f"- **Class Imbalance Ratio (Majority : Minority):** "
        f"`{target['imbalance_ratio_majority_to_minority']} : 1`",
        "",
        "## 4. Feature Classification (Observed Predictor Columns)",
        "",
        f"- **Numerical Features ({len(groups['numerical_features'])}):** "
        + ", ".join(f"`{c}`" for c in groups["numerical_features"]),
        f"- **Categorical Features ({len(groups['categorical_features'])}):** "
        + ", ".join(f"`{c}`" for c in groups["categorical_features"]),
        f"- **Binary Predictor Features ({len(groups['binary_features'])}):** "
        + ", ".join(f"`{c}`" for c in groups["binary_features"]),
        f"- **Documented Ordinal Features ({len(groups['ordinal_features'])}):** "
        + ", ".join(f"`{c}`" for c in groups["ordinal_features"]),
        "",
        "## 5. Key Column Inspection",
        "",
        "| Column | Dtype | Missing | Unique | Summary |",
        "|---|---|---:|---:|---|",
    ]

    for col, info in report["key_column_inspection"].items():
        if not info.get("present"):
            lines.append(f"| `{col}` | N/A | N/A | N/A | Not present |")
            continue
        if "min" in info:
            summary = f"min={info['min']}, max={info['max']}, mean={info['mean']}"
        else:
            top_str = ", ".join(f"{k}: {v}" for k, v in info.get("top_values", {}).items())
            summary = top_str
        lines.append(
            f"| `{col}` | `{info['dtype']}` | {info['missing_count']} | "
            f"{info['unique_count']} | {summary} |"
        )

    lines.extend(
        [
            "",
            "## 6. Comparison Against Expected Reference Values",
            "",
            f"- **Expected Dimensions:** {ref['expected']['expected_rows']} rows x "
            f"{ref['expected']['expected_columns']} columns",
            f"- **Expected Target Counts:** `Yes` = {ref['expected']['expected_target_yes']}, "
            f"`No` = {ref['expected']['expected_target_no']}",
            f"- **Matches Reference Exactly:** `{ref['matches_ibm_reference']}`",
            f"- **Deviations:** {ref['deviations'] if ref['deviations'] else 'None'}",
            "",
            "## 7. Recommendations for Phase 2 Preprocessing",
            "",
            f"- **Remove Constant Columns (in pipeline only):** `{recs['drop_constant_columns']}`",
            f"- **Remove Identifier Columns (in pipeline only):** `{recs['drop_identifier_columns']}`",
            f"- **Encode Categorical Features:** `{recs['requires_categorical_encoding']}`",
            f"- **Leakage Guardrail:** {recs['notes']}",
            "",
        ]
    )
    return "\n".join(lines)


def save_validation_reports(
    report: dict[str, Any],
    json_path: Path = config.DATASET_VALIDATION_JSON_PATH,
    md_path: Path = config.DATASET_VALIDATION_MD_PATH,
) -> tuple[Path, Path]:
    """Persist computed validation results to JSON and Markdown report files."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)

    portable_report = dict(report)
    if isinstance(portable_report.get("file_metadata"), dict):
        meta_copy = dict(portable_report["file_metadata"])
        meta_copy.pop("resolved_path", None)
        portable_report["file_metadata"] = meta_copy

    json_path.write_text(json.dumps(portable_report, indent=2), encoding="utf-8")
    md_path.write_text(format_validation_markdown(portable_report), encoding="utf-8")
    return json_path, md_path
