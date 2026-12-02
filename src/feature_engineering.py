"""Candidate feature engineering transformations for AttritionAI.

All ratio features are computed deterministically with explicit zero-division
guards and implemented as a scikit-learn compatible transformer so they can be
evaluated inside cross-validation folds without leaking test-set information.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ENGINEERED_FEATURE_DEFINITIONS: dict[str, dict[str, str]] = {
    "TenureToTotalExperienceRatio": {
        "formula": "YearsAtCompany / TotalWorkingYears (0.0 when TotalWorkingYears <= 0)",
        "rationale": "Measures share of total career spent with the current employer.",
    },
    "PromotionStagnationRatio": {
        "formula": "YearsSinceLastPromotion / YearsAtCompany (0.0 when YearsAtCompany <= 0)",
        "rationale": "Captures proportion of company tenure elapsed since last promotion.",
    },
    "RoleDurationRatio": {
        "formula": "YearsInCurrentRole / YearsAtCompany (0.0 when YearsAtCompany <= 0)",
        "rationale": "Indicates career mobility vs. prolonged stay in the same role.",
    },
    "ManagerDurationRatio": {
        "formula": "YearsWithCurrManager / YearsAtCompany (0.0 when YearsAtCompany <= 0)",
        "rationale": "Reflects stability of reporting relationship relative to company tenure.",
    },
}

ENGINEERED_FEATURE_NAMES: tuple[str, ...] = tuple(ENGINEERED_FEATURE_DEFINITIONS.keys())


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> np.ndarray:
    """Safely divide two numeric series, returning 0.0 wherever denominator <= 0 or NaN."""
    num_arr = pd.to_numeric(numerator, errors="coerce").to_numpy(dtype=float)
    den_arr = pd.to_numeric(denominator, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(num_arr) & np.isfinite(den_arr) & (den_arr > 0.0)
    result = np.zeros(len(num_arr), dtype=float)
    np.divide(num_arr, den_arr, out=result, where=valid)
    return np.clip(result, 0.0, None)


def add_engineered_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``dataframe`` enriched with candidate ratio features."""
    df = dataframe.copy()
    required = {
        "YearsAtCompany",
        "TotalWorkingYears",
        "YearsSinceLastPromotion",
        "YearsInCurrentRole",
        "YearsWithCurrManager",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(
            f"Cannot compute engineered features; missing required columns: {missing}"
        )

    df["TenureToTotalExperienceRatio"] = _safe_divide(
        df["YearsAtCompany"], df["TotalWorkingYears"]
    )
    df["PromotionStagnationRatio"] = _safe_divide(
        df["YearsSinceLastPromotion"], df["YearsAtCompany"]
    )
    df["RoleDurationRatio"] = _safe_divide(
        df["YearsInCurrentRole"], df["YearsAtCompany"]
    )
    df["ManagerDurationRatio"] = _safe_divide(
        df["YearsWithCurrManager"], df["YearsAtCompany"]
    )
    return df


class EngineeredFeatureBuilder(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer that optionally appends engineered tenure ratios."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def fit(self, X: pd.DataFrame, y: Any = None) -> EngineeredFeatureBuilder:
        """Stateless transformer; records input column names for inspection."""
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Append engineered ratio features when ``enabled=True``."""
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if not self.enabled:
            return df
        return add_engineered_features(df)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return output column names preserving order."""
        base = (
            list(input_features)
            if input_features is not None
            else list(getattr(self, "feature_names_in_", []))
        )
        if not self.enabled:
            return np.asarray(base, dtype=object)
        return np.asarray(base + list(ENGINEERED_FEATURE_NAMES), dtype=object)
