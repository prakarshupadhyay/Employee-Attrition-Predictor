"""Dataset loading and integrity verification utilities for AttritionAI.

This module provides safe, read-only loading of the HR attrition dataset from
disk, path resolution relative to the project root, SHA-256 integrity hashing,
and explicit error classes for missing, empty, or malformed CSV files.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

import config


class DatasetLoadError(Exception):
    """Base exception raised when a dataset cannot be loaded safely."""


class DatasetNotFoundError(DatasetLoadError, FileNotFoundError):
    """Raised when the target dataset file does not exist on disk."""


class DatasetEmptyError(DatasetLoadError, ValueError):
    """Raised when the dataset file is empty or contains zero employee rows."""


class DatasetFormatError(DatasetLoadError, ValueError):
    """Raised when the file is not a valid readable CSV dataset."""


def resolve_dataset_path(dataset_path: str | Path | None = None) -> Path:
    """Resolve a dataset path to an absolute ``Path`` object.

    If ``dataset_path`` is ``None``, defaults to ``config.RAW_DATASET_PATH``.
    Relative paths are resolved against ``config.BASE_DIR`` when not already
    present relative to the current working directory.
    """
    if dataset_path is None:
        return config.RAW_DATASET_PATH.resolve()

    candidate = Path(dataset_path)
    if candidate.is_absolute():
        return candidate

    cwd_candidate = candidate.resolve()
    if cwd_candidate.exists():
        return cwd_candidate

    return (config.BASE_DIR / candidate).resolve()


def compute_file_sha256(file_path: str | Path) -> str:
    """Compute the uppercase SHA-256 hex digest of a file without modifying it."""
    path = Path(file_path)
    sha256 = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest().upper()


def load_dataset(dataset_path: str | Path | None = None) -> pd.DataFrame:
    """Load the HR attrition CSV dataset into a pandas DataFrame.

    Raises:
        DatasetNotFoundError: If the resolved path does not exist or is a directory.
        DatasetFormatError: If the extension or CSV syntax cannot be parsed.
        DatasetEmptyError: If the CSV file has 0 bytes, no columns, or 0 data rows.
    """
    resolved_path = resolve_dataset_path(dataset_path)

    if not resolved_path.exists():
        raise DatasetNotFoundError(
            f"Dataset file not found at: {resolved_path}. "
            f"Expected canonical location: {config.RAW_DATASET_PATH}"
        )

    if not resolved_path.is_file():
        raise DatasetNotFoundError(
            f"Dataset path is not a regular file: {resolved_path}"
        )

    if resolved_path.suffix.lower() != ".csv":
        raise DatasetFormatError(
            f"Unsupported file format '{resolved_path.suffix}'. "
            "Expected a '.csv' dataset file."
        )

    if resolved_path.stat().st_size == 0:
        raise DatasetEmptyError(f"Dataset file is empty (0 bytes): {resolved_path}")

    try:
        dataframe = pd.read_csv(resolved_path, encoding="utf-8-sig")
    except pd.errors.EmptyDataError as exc:
        raise DatasetEmptyError(
            f"Dataset file contains no parseable columns or rows: {resolved_path}"
        ) from exc
    except (pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
        raise DatasetFormatError(
            f"Failed to parse CSV dataset '{resolved_path}': {exc}"
        ) from exc

    if dataframe.empty or len(dataframe.columns) == 0:
        raise DatasetEmptyError(
            f"Dataset loaded from '{resolved_path}' contains 0 employee records."
        )

    return dataframe


def load_dataset_with_metadata(
    dataset_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the dataset and return both the DataFrame and file-level metadata."""
    resolved_path = resolve_dataset_path(dataset_path)
    dataframe = load_dataset(resolved_path)

    try:
        relative_path = str(resolved_path.relative_to(config.BASE_DIR)).replace("\\", "/")
    except ValueError:
        relative_path = str(resolved_path).replace("\\", "/")

    metadata: dict[str, Any] = {
        "filename": resolved_path.name,
        "resolved_path": str(resolved_path),
        "relative_path": relative_path,
        "file_size_bytes": resolved_path.stat().st_size,
        "sha256": compute_file_sha256(resolved_path),
        "rows": int(dataframe.shape[0]),
        "columns": int(dataframe.shape[1]),
    }
    return dataframe, metadata
