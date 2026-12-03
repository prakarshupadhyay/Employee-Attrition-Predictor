"""Shared Streamlit UI helpers, cached loaders, and validation utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from src.data_loader import DatasetLoadError, load_dataset_with_metadata
from src.data_validator import validate_dataset
from src.explainability import (
    ShapExplanationBundle,
    build_shap_explainer,
    compute_global_shap_importance,
)
from src.predict import LoadedArtifacts, ModelNotAvailableError, load_prediction_artifacts

PALETTE = {
    "canvas": "#0B1120",
    "sidebar": "#111827",
    "card": "#162033",
    "elevated": "#1E293B",
    "border": "#263247",
    "indigo": "#6366F1",
    "indigo_light": "#818CF8",
    "text_primary": "#F8FAFC",
    "text_secondary": "#CBD5E1",
    "text_muted": "#94A3B8",
    "retained": "#34D399",
    "warning": "#FBBF24",
    "attrition": "#FB7185",
}

ORDINAL_DISPLAY_OPTIONS: dict[str, dict[int, str]] = {
    "Education": {
        1: "1 — Below College",
        2: "2 — College",
        3: "3 — Bachelor",
        4: "4 — Master",
        5: "5 — Doctor",
    },
    "EnvironmentSatisfaction": {
        1: "1 — Low",
        2: "2 — Medium",
        3: "3 — High",
        4: "4 — Very High",
    },
    "JobInvolvement": {
        1: "1 — Low",
        2: "2 — Medium",
        3: "3 — High",
        4: "4 — Very High",
    },
    "JobLevel": {
        1: "1 — Entry Level",
        2: "2 — Associate / Mid",
        3: "3 — Senior",
        4: "4 — Manager / Lead",
        5: "5 — Executive",
    },
    "JobSatisfaction": {
        1: "1 — Low",
        2: "2 — Medium",
        3: "3 — High",
        4: "4 — Very High",
    },
    "PerformanceRating": {
        3: "3 — Excellent",
        4: "4 — Outstanding",
    },
    "RelationshipSatisfaction": {
        1: "1 — Low",
        2: "2 — Medium",
        3: "3 — High",
        4: "4 — Very High",
    },
    "StockOptionLevel": {
        0: "0 — None",
        1: "1 — Low",
        2: "2 — Medium",
        3: "3 — High",
    },
    "WorkLifeBalance": {
        1: "1 — Bad",
        2: "2 — Good",
        3: "3 — Better",
        4: "4 — Best",
    },
}


def inject_design_system() -> None:
    """Load and inject the local CSS design tokens cleanly."""
    css_path = config.BASE_DIR / "assets" / "styles.css"
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_page_header(kicker: str, title: str, subtitle: str) -> None:
    """Render consistent top page header."""
    st.markdown(
        f"""
        <div class="page-header">
            <div class="page-kicker">{kicker}</div>
            <h1 class="page-title">{title}</h1>
            <p class="page-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    note: str,
    accent: str = "indigo",
) -> None:
    """Render a high-signal KPI card using tabular numerals."""
    accent_class = {
        "retained": "kpi-accent-retained",
        "attrition": "kpi-accent-attrition",
        "indigo": "kpi-accent-indigo",
    }.get(accent, "kpi-accent-indigo")
    st.markdown(
        f"""
        <div class="kpi-card {accent_class}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    """Render a concise academic project disclaimer."""
    st.markdown(
        '<div class="disclaimer-box">'
        "<strong>Educational ML Project:</strong> Predictions reflect historical patterns "
        "in this dataset and are intended for academic study only, not real-world HR or "
        "employment decisions."
        "</div>",
        unsafe_allow_html=True,
    )


def format_algorithm_name(algo_name: str) -> str:
    """Insert readable spaces in classifier class names for narrow KPI cards."""
    mapping = {
        "LogisticRegression": "Logistic Regression",
        "DecisionTree": "Decision Tree",
        "RandomForest": "Random Forest",
        "GradientBoosting": "Gradient Boosting",
        "KNeighbors": "K-Nearest Neighbors",
        "DummyClassifier": "Dummy Classifier",
    }
    return mapping.get(algo_name, algo_name)


def apply_plotly_theme(fig: go.Figure, height: int = 360) -> go.Figure:
    """Apply consistent dark-navy styling and accessible hover contrast to Plotly charts."""
    fig.update_layout(
        paper_bgcolor=PALETTE["card"],
        plot_bgcolor=PALETTE["card"],
        font={"color": PALETTE["text_secondary"], "family": "sans-serif", "size": 12},
        title={"font": {"color": PALETTE["text_primary"], "size": 14}, "automargin": True},
        margin={"l": 24, "r": 32, "t": 54, "b": 46},
        height=height,
        hoverlabel={
            "bgcolor": PALETTE["elevated"],
            "bordercolor": PALETTE["indigo"],
            "font": {"color": PALETTE["text_primary"], "size": 12},
        },
        legend={
            "font": {"color": PALETTE["text_secondary"]},
            "bgcolor": "rgba(0,0,0,0)",
        },
    )
    fig.update_xaxes(
        gridcolor=PALETTE["border"],
        zerolinecolor=PALETTE["border"],
        automargin=True,
    )
    fig.update_yaxes(
        gridcolor=PALETTE["border"],
        zerolinecolor=PALETTE["border"],
        automargin=True,
    )
    return fig


def _file_mtime(path: Path) -> float:
    """Return file mtime for cache invalidation without touching contents."""
    return path.stat().st_mtime if path.exists() else -1.0


@st.cache_data(show_spinner=False)
def get_cached_dataset_bundle(
    dataset_path_str: str,
    mtime: float,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Load and validate the dataset once per file modification timestamp."""
    _ = mtime
    dataframe, metadata = load_dataset_with_metadata(dataset_path_str)
    report = validate_dataset(dataframe, metadata)
    return dataframe, metadata, report


def try_load_dataset() -> tuple[pd.DataFrame | None, dict[str, Any] | None, dict[str, Any] | None, str | None]:
    """Safely load canonical dataset, returning an explicit error string on failure."""
    ds_path = config.RAW_DATASET_PATH
    try:
        df, meta, report = get_cached_dataset_bundle(str(ds_path), _file_mtime(ds_path))
        return df, meta, report, None
    except DatasetLoadError as exc:
        return None, None, None, str(exc)


@st.cache_resource(show_spinner=False)
def _cached_model_artifacts(
    model_path_str: str,
    meta_mtime: float,
    model_mtime: float,
) -> LoadedArtifacts:
    """Deserialize frozen Joblib pipeline and schemas once per artifact version."""
    _ = (meta_mtime, model_mtime)
    return load_prediction_artifacts(model_path=Path(model_path_str))


def try_load_model_artifacts() -> tuple[LoadedArtifacts | None, str | None]:
    """Safely load saved Phase 2 model artifacts without triggering training."""
    try:
        artifacts = _cached_model_artifacts(
            str(config.BEST_MODEL_PATH),
            _file_mtime(config.MODEL_METADATA_PATH),
            _file_mtime(config.BEST_MODEL_PATH),
        )
        return artifacts, None
    except ModelNotAvailableError as exc:
        return None, str(exc)


@st.cache_data(show_spinner=False)
def get_cached_reports(
    cv_mtime: float,
    comp_mtime: float,
    test_mtime: float,
    eda_mtime: float,
) -> dict[str, Any]:
    """Load saved Phase 2 CSV/JSON evaluation and EDA artifacts."""
    _ = (cv_mtime, comp_mtime, test_mtime, eda_mtime)
    data: dict[str, Any] = {}
    if config.CV_RESULTS_CSV_PATH.exists():
        data["cv_df"] = pd.read_csv(config.CV_RESULTS_CSV_PATH)
    if config.MODEL_COMPARISON_CSV_PATH.exists():
        data["comparison_df"] = pd.read_csv(config.MODEL_COMPARISON_CSV_PATH)
    if config.TEST_METRICS_JSON_PATH.exists():
        data["test_metrics"] = json.loads(
            config.TEST_METRICS_JSON_PATH.read_text(encoding="utf-8")
        )
    if config.EDA_SUMMARY_JSON_PATH.exists():
        data["eda_summary"] = json.loads(
            config.EDA_SUMMARY_JSON_PATH.read_text(encoding="utf-8")
        )
    if config.SPLIT_MANIFEST_PATH.exists():
        data["split_manifest"] = json.loads(
            config.SPLIT_MANIFEST_PATH.read_text(encoding="utf-8")
        )
    if config.HYPERPARAMETER_RESULTS_JSON_PATH.exists():
        data["hyperparameter_results"] = json.loads(
            config.HYPERPARAMETER_RESULTS_JSON_PATH.read_text(encoding="utf-8")
        )
    if config.FAIRNESS_ANALYSIS_JSON_PATH.exists():
        data["fairness"] = json.loads(
            config.FAIRNESS_ANALYSIS_JSON_PATH.read_text(encoding="utf-8")
        )
    return data


def load_saved_reports() -> dict[str, Any]:
    """Convenience wrapper for cached Phase 2 report loading."""
    return get_cached_reports(
        _file_mtime(config.CV_RESULTS_CSV_PATH),
        _file_mtime(config.MODEL_COMPARISON_CSV_PATH),
        _file_mtime(config.TEST_METRICS_JSON_PATH),
        _file_mtime(config.EDA_SUMMARY_JSON_PATH),
    )


@st.cache_resource(show_spinner=False)
def get_cached_shap_bundle(
    run_id: str,
    model_mtime: float,
) -> ShapExplanationBundle:
    """Initialize and cache the deterministic training-background SHAP explainer."""
    _ = (run_id, model_mtime)
    artifacts = _cached_model_artifacts(
        str(config.BEST_MODEL_PATH),
        _file_mtime(config.MODEL_METADATA_PATH),
        model_mtime,
    )
    return build_shap_explainer(artifacts.model)


@st.cache_data(show_spinner=False)
def get_cached_global_shap(run_id: str, top_n: int = 10) -> pd.DataFrame:
    """Compute and cache global mean(|SHAP|) across training samples."""
    artifacts = _cached_model_artifacts(
        str(config.BEST_MODEL_PATH),
        _file_mtime(config.MODEL_METADATA_PATH),
        _file_mtime(config.BEST_MODEL_PATH),
    )
    bundle = get_cached_shap_bundle(run_id, _file_mtime(config.BEST_MODEL_PATH))
    return compute_global_shap_importance(bundle, artifacts.model, top_n=top_n)


@st.cache_data(show_spinner=False)
def get_demo_employee_profiles(run_id: str) -> dict[str, dict[str, Any]]:
    """Select legitimate Low-Risk and High-Risk demo profiles from training records."""
    _ = run_id
    artifacts = _cached_model_artifacts(
        str(config.BEST_MODEL_PATH),
        _file_mtime(config.MODEL_METADATA_PATH),
        _file_mtime(config.BEST_MODEL_PATH),
    )
    raw_df = pd.read_csv(config.RAW_DATASET_PATH, encoding="utf-8-sig")
    split = json.loads(config.SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    train_df = raw_df.loc[split["train_indices"]].copy()

    input_cols = list(artifacts.feature_schema["input_features"])
    probs = artifacts.model.predict_proba(train_df[input_cols])[:, 1]
    train_df["model_prob"] = probs

    low_candidates = train_df[
        (train_df[config.TARGET_COLUMN] == config.NEGATIVE_CLASS)
        & (train_df["model_prob"] < 0.15)
    ].sort_values("model_prob", ascending=True)
    high_candidates = train_df[
        (train_df[config.TARGET_COLUMN] == config.POSITIVE_CLASS)
        & (train_df["model_prob"] >= 0.65)
    ].sort_values("model_prob", ascending=False)

    # Pick clean mid-range representative rows so they aren't extreme outliers
    low_row = low_candidates.iloc[min(10, len(low_candidates) - 1)]
    high_row = high_candidates.iloc[min(3, len(high_candidates) - 1)]

    def _to_clean_dict(row: pd.Series) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        for col in input_cols:
            val = row[col]
            if hasattr(val, "item"):
                val = val.item()
            payload[col] = val
        return payload

    return {
        "low_risk": {
            "source_row_index": int(low_row.name),
            "actual_attrition": str(low_row[config.TARGET_COLUMN]),
            "features": _to_clean_dict(low_row),
        },
        "high_risk": {
            "source_row_index": int(high_row.name),
            "actual_attrition": str(high_row[config.TARGET_COLUMN]),
            "features": _to_clean_dict(high_row),
        },
    }


def get_default_employee_inputs(feature_schema: dict[str, Any]) -> dict[str, Any]:
    """Build clean baseline form defaults from training medians and sorted categories."""
    ranges = feature_schema["numeric_reference_ranges"]
    allowed = feature_schema["categorical_allowed_values"]
    defaults: dict[str, Any] = {}
    for col in feature_schema["input_features"]:
        if col in allowed:
            # Default OverTime to "No" and first sorted category otherwise
            opts = allowed[col]
            defaults[col] = "No" if col == "OverTime" and "No" in opts else opts[0]
        elif col in ranges:
            defaults[col] = int(round(float(ranges[col]["median"])))
    # Ensure baseline defaults satisfy career-tenure consistency
    total_exp = max(int(defaults.get("TotalWorkingYears", 10)), 1)
    years_co = min(int(defaults.get("YearsAtCompany", 5)), total_exp)
    defaults["TotalWorkingYears"] = total_exp
    defaults["YearsAtCompany"] = years_co
    defaults["YearsInCurrentRole"] = min(int(defaults.get("YearsInCurrentRole", 3)), years_co)
    defaults["YearsWithCurrManager"] = min(int(defaults.get("YearsWithCurrManager", 3)), years_co)
    defaults["YearsSinceLastPromotion"] = min(int(defaults.get("YearsSinceLastPromotion", 1)), years_co)
    return defaults


def validate_employee_form_logic(payload: dict[str, Any]) -> list[str]:
    """Verify logical consistency of employee career/tenure inputs before prediction."""
    errors: list[str] = []
    numeric_non_neg = (
        "DailyRate",
        "DistanceFromHome",
        "HourlyRate",
        "MonthlyIncome",
        "MonthlyRate",
        "NumCompaniesWorked",
        "PercentSalaryHike",
        "TotalWorkingYears",
        "TrainingTimesLastYear",
        "YearsAtCompany",
        "YearsInCurrentRole",
        "YearsSinceLastPromotion",
        "YearsWithCurrManager",
    )
    for col in numeric_non_neg:
        val = payload.get(col)
        if val is None or float(val) < 0:
            errors.append(f"`{col}` cannot be negative or empty.")

    total_exp = float(payload.get("TotalWorkingYears", 0))
    years_co = float(payload.get("YearsAtCompany", 0))
    years_role = float(payload.get("YearsInCurrentRole", 0))
    years_mgr = float(payload.get("YearsWithCurrManager", 0))
    years_promo = float(payload.get("YearsSinceLastPromotion", 0))

    if years_co > total_exp:
        errors.append(
            f"Years at Company ({int(years_co)}) cannot exceed Total Working Years ({int(total_exp)})."
        )
    if years_role > years_co:
        errors.append(
            f"Years in Current Role ({int(years_role)}) cannot exceed Years at Company ({int(years_co)})."
        )
    if years_mgr > years_co:
        errors.append(
            f"Years With Current Manager ({int(years_mgr)}) cannot exceed Years at Company ({int(years_co)})."
        )
    if years_promo > years_co:
        errors.append(
            f"Years Since Last Promotion ({int(years_promo)}) cannot exceed Years at Company ({int(years_co)})."
        )
    return errors
