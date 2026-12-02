"""Automated Phase 1 tests for dataset loading, validation, and integrity."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import config
from src.data_loader import (
    DatasetEmptyError,
    DatasetFormatError,
    DatasetNotFoundError,
    compute_file_sha256,
    load_dataset,
    load_dataset_with_metadata,
    resolve_dataset_path,
)
from src.data_validator import (
    detect_constant_columns,
    save_validation_reports,
    validate_dataset,
    validate_required_columns,
    validate_target_column,
)


def _sample_valid_dataframe() -> pd.DataFrame:
    """Create a small synthetic DataFrame for unit tests without touching raw data."""
    return pd.DataFrame(
        {
            "Age": [30, 42, 27, 35],
            "Attrition": ["Yes", "No", "No", "Yes"],
            "Department": ["Sales", "Research & Development", "Human Resources", "Sales"],
            "EmployeeCount": [1, 1, 1, 1],
            "EmployeeNumber": [101, 102, 103, 104],
            "JobRole": ["Sales Executive", "Research Scientist", "HR", "Sales Rep"],
            "JobSatisfaction": [2, 4, 3, 1],
            "MonthlyIncome": [4500, 9200, 3800, 3100],
            "Over18": ["Y", "Y", "Y", "Y"],
            "OverTime": ["Yes", "No", "No", "Yes"],
            "StandardHours": [80, 80, 80, 80],
            "YearsAtCompany": [3, 10, 2, 1],
        }
    )


def test_resolve_dataset_path_defaults_to_canonical_raw_csv() -> None:
    resolved = resolve_dataset_path()
    assert resolved == config.RAW_DATASET_PATH.resolve()
    assert resolved.name == "WA_Fn-UseC_-HR-Employee-Attrition.csv"


def test_resolve_dataset_path_handles_relative_and_absolute(tmp_path: Path) -> None:
    custom = tmp_path / "sample.csv"
    custom.write_text("a,b\n1,2\n", encoding="utf-8")
    assert resolve_dataset_path(custom) == custom

    rel = Path("data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv")
    assert resolve_dataset_path(rel) == config.RAW_DATASET_PATH.resolve()


def test_load_canonical_dataset_success_and_integrity() -> None:
    before_hash = compute_file_sha256(config.RAW_DATASET_PATH)
    df, meta = load_dataset_with_metadata()
    after_hash = compute_file_sha256(config.RAW_DATASET_PATH)

    assert before_hash == after_hash
    assert len(before_hash) == 64
    assert df.shape == (1470, 35)
    assert meta["rows"] == 1470
    assert meta["columns"] == 35
    assert meta["filename"] == "WA_Fn-UseC_-HR-Employee-Attrition.csv"


def test_missing_dataset_raises_not_found(tmp_path: Path) -> None:
    missing_file = tmp_path / "does_not_exist.csv"
    with pytest.raises(DatasetNotFoundError):
        load_dataset(missing_file)


def test_directory_path_raises_not_found(tmp_path: Path) -> None:
    with pytest.raises(DatasetNotFoundError):
        load_dataset(tmp_path)


def test_invalid_file_extension_raises_format_error(tmp_path: Path) -> None:
    invalid_ext = tmp_path / "dataset.txt"
    invalid_ext.write_text("Age,Attrition\n30,Yes\n", encoding="utf-8")
    with pytest.raises(DatasetFormatError):
        load_dataset(invalid_ext)


def test_empty_file_and_header_only_raise_empty_error(tmp_path: Path) -> None:
    zero_bytes = tmp_path / "empty.csv"
    zero_bytes.write_text("", encoding="utf-8")
    with pytest.raises(DatasetEmptyError):
        load_dataset(zero_bytes)

    header_only = tmp_path / "header_only.csv"
    header_only.write_text("Age,Attrition,Department\n", encoding="utf-8")
    with pytest.raises(DatasetEmptyError):
        load_dataset(header_only)


def test_required_column_validation() -> None:
    df = _sample_valid_dataframe()
    assert validate_required_columns(df) == []

    df_missing = df.drop(columns=["MonthlyIncome", "OverTime"])
    missing = validate_required_columns(df_missing)
    assert missing == ["MonthlyIncome", "OverTime"]


def test_target_validation_valid_and_invalid_cases() -> None:
    df = _sample_valid_dataframe()
    summary = validate_target_column(df)
    assert summary["is_valid"] is True
    assert summary["yes_count"] == 2
    assert summary["no_count"] == 2
    assert summary["attrition_rate_pct"] == 50.0
    assert summary["retained_rate_pct"] == 50.0
    assert summary["imbalance_ratio_majority_to_minority"] == 1.0

    # Unexpected target category
    df_bad_target = df.copy()
    df_bad_target.loc[0, "Attrition"] = "Maybe"
    bad_summary = validate_target_column(df_bad_target)
    assert bad_summary["is_valid"] is False
    assert "Maybe" in bad_summary["unexpected_values"]

    # Missing target column
    df_no_target = df.drop(columns=["Attrition"])
    missing_summary = validate_target_column(df_no_target)
    assert missing_summary["present"] is False
    assert missing_summary["is_valid"] is False


def test_dimension_and_attrition_calculations_on_canonical_data() -> None:
    df, meta = load_dataset_with_metadata()
    report = validate_dataset(df, meta)

    assert report["is_valid"] is True
    assert report["dimensions"]["total_records"] == 1470
    assert report["dimensions"]["total_columns"] == 35
    assert report["dimensions"]["predictor_column_count"] == 34
    assert report["dimensions"]["target_column"] == "Attrition"
    assert report["target_distribution"]["yes_count"] == 237
    assert report["target_distribution"]["no_count"] == 1233
    assert report["target_distribution"]["attrition_rate_pct"] == 16.12
    assert report["target_distribution"]["retained_rate_pct"] == 83.88
    assert report["data_quality"]["total_missing_cells"] == 0
    assert report["data_quality"]["duplicate_rows"] == 0


def test_constant_column_and_duplicate_detection() -> None:
    df = _sample_valid_dataframe()
    constants = detect_constant_columns(df)
    constant_names = [item["column"] for item in constants]
    assert constant_names == ["EmployeeCount", "Over18", "StandardHours"]

    df_with_dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    report = validate_dataset(df_with_dup)
    assert report["data_quality"]["duplicate_rows"] == 1
    assert report["dimensions"]["total_records"] == 5


def test_save_validation_reports_writes_outputs(tmp_path: Path) -> None:
    df = _sample_valid_dataframe()
    report = validate_dataset(df, {"filename": "fixture.csv", "sha256": "ABC123"})

    json_out = tmp_path / "validation.json"
    md_out = tmp_path / "validation.md"
    saved_json, saved_md = save_validation_reports(report, json_out, md_out)

    assert saved_json.exists()
    assert saved_md.exists()
    assert '"total_records": 4' in saved_json.read_text(encoding="utf-8")
    assert "Dataset Validation Report" in saved_md.read_text(encoding="utf-8")
