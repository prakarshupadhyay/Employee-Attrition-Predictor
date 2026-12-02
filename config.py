"""Central configuration for AttritionAI (Project ID: 104).

Stores canonical filesystem paths, dataset schema definitions, validation
reference expectations, ML training/evaluation configuration, and visual theme
constants so that data loading, EDA, modeling, testing, and the Streamlit UI
stay consistent without hardcoded absolute paths.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project Metadata
# ---------------------------------------------------------------------------
PROJECT_ID = "104"
PROJECT_NAME = "Employee Attrition Predictor"
APP_TITLE = "AttritionAI — Employee Attrition Intelligence"
APP_SUBTITLE = (
    "Academic HR Workforce Analytics & Supervised Machine Learning "
    "Decision-Support System"
)
APP_DISCLAIMER = (
    "Educational Decision-Support Demonstration: Predictions reflect statistical "
    "patterns in historical HR data and must not be used as the sole basis for "
    "real-world employment decisions."
)

# ---------------------------------------------------------------------------
# Canonical Directory & File Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

DEFAULT_DATASET_FILENAME = "WA_Fn-UseC_-HR-Employee-Attrition.csv"
RAW_DATASET_PATH = RAW_DATA_DIR / DEFAULT_DATASET_FILENAME
SPLIT_MANIFEST_PATH = PROCESSED_DATA_DIR / "split_manifest.json"

MODELS_DIR = BASE_DIR / "models"
CANDIDATE_MODELS_DIR = MODELS_DIR / "candidates"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
FEATURE_SCHEMA_PATH = MODELS_DIR / "feature_schema.json"
DECISION_THRESHOLD_PATH = MODELS_DIR / "decision_threshold.json"
TRAINING_MANIFEST_PATH = MODELS_DIR / "training_manifest.json"

REPORTS_DIR = BASE_DIR / "reports"
AUDITS_DIR = REPORTS_DIR / "audits"
FIGURES_DIR = REPORTS_DIR / "figures"
EDA_FIGURES_DIR = FIGURES_DIR / "eda"
MODEL_FIGURES_DIR = FIGURES_DIR / "models"
LEGACY_ARCHIVE_DIR = BASE_DIR / "legacy_archive"

DATASET_VALIDATION_JSON_PATH = AUDITS_DIR / "dataset_validation.json"
DATASET_VALIDATION_MD_PATH = AUDITS_DIR / "dataset_validation.md"
LEGACY_AUDIT_MD_PATH = AUDITS_DIR / "legacy_project_audit.md"

EDA_REPORT_PATH = REPORTS_DIR / "eda_report.md"
EDA_SUMMARY_JSON_PATH = REPORTS_DIR / "eda_summary.json"
MODEL_TRAINING_REPORT_PATH = REPORTS_DIR / "model_training_report.md"
MODEL_EVALUATION_REPORT_PATH = REPORTS_DIR / "model_evaluation_report.md"
MODEL_COMPARISON_CSV_PATH = REPORTS_DIR / "model_comparison.csv"
CV_RESULTS_CSV_PATH = REPORTS_DIR / "cross_validation_results.csv"
TEST_METRICS_JSON_PATH = REPORTS_DIR / "test_metrics.json"
HYPERPARAMETER_RESULTS_JSON_PATH = REPORTS_DIR / "hyperparameter_results.json"
FEATURE_IMPORTANCE_CSV_PATH = REPORTS_DIR / "feature_importance.csv"
THRESHOLD_ANALYSIS_CSV_PATH = REPORTS_DIR / "threshold_analysis.csv"
FAIRNESS_ANALYSIS_JSON_PATH = REPORTS_DIR / "fairness_analysis.json"
ACADEMIC_METHODOLOGY_PATH = REPORTS_DIR / "academic_ml_methodology.md"

# ---------------------------------------------------------------------------
# Dataset Schema & Validation Constants
# ---------------------------------------------------------------------------
TARGET_COLUMN = "Attrition"
POSITIVE_CLASS = "Yes"
NEGATIVE_CLASS = "No"
ALLOWED_TARGET_VALUES = (POSITIVE_CLASS, NEGATIVE_CLASS)
TARGET_MAPPING: dict[str, int] = {POSITIVE_CLASS: 1, NEGATIVE_CLASS: 0}

# Columns that serve as unique identifiers or carry constant values across rows.
# Excluded in ML preprocessing pipelines, never removed from the raw CSV.
IDENTIFIER_COLUMNS = ("EmployeeNumber",)
KNOWN_CONSTANT_COLUMNS = ("EmployeeCount", "Over18", "StandardHours")
EXCLUDED_ALWAYS_COLUMNS = IDENTIFIER_COLUMNS + KNOWN_CONSTANT_COLUMNS

# Protected / sensitive personal attributes kept for descriptive EDA and
# fairness-oriented evaluation only, excluded from the primary predictive set.
SENSITIVE_DEMOGRAPHIC_COLUMNS = ("Gender", "Age", "MaritalStatus")
EXCLUDED_MODEL_COLUMNS = EXCLUDED_ALWAYS_COLUMNS + SENSITIVE_DEMOGRAPHIC_COLUMNS

# Columns whose integer codes represent ordered scales in the IBM HR dataset
# documentation (preserved numerically rather than one-hot encoded).
ORDINAL_FEATURE_SCALES: dict[str, str] = {
    "Education": "1=Below College, 2=College, 3=Bachelor, 4=Master, 5=Doctor",
    "EnvironmentSatisfaction": "1=Low, 2=Medium, 3=High, 4=Very High",
    "JobInvolvement": "1=Low, 2=Medium, 3=High, 4=Very High",
    "JobLevel": "1=Entry to 5=Executive",
    "JobSatisfaction": "1=Low, 2=Medium, 3=High, 4=Very High",
    "PerformanceRating": "1=Low, 2=Good, 3=Excellent, 4=Outstanding",
    "RelationshipSatisfaction": "1=Low, 2=Medium, 3=High, 4=Very High",
    "StockOptionLevel": "0=None to 3=High",
    "WorkLifeBalance": "1=Bad, 2=Good, 3=Better, 4=Best",
}

# Key IBM HR dataset columns explicitly inspected during validation.
KEY_INSPECTION_COLUMNS = (
    "EmployeeNumber",
    "EmployeeCount",
    "StandardHours",
    "Over18",
    "Age",
    "MonthlyIncome",
    "OverTime",
    "JobSatisfaction",
    "Department",
    "JobRole",
    "YearsAtCompany",
    "Attrition",
)

# Minimum expected columns needed for Phase 1 validation and dashboard display.
REQUIRED_COLUMNS = (
    "Age",
    "Attrition",
    "Department",
    "JobRole",
    "JobSatisfaction",
    "MonthlyIncome",
    "OverTime",
    "YearsAtCompany",
)

# Reference expectations from the public IBM HR dataset specification.
# Used solely for comparison in audit reports—never to alter or fabricate data.
IBM_REFERENCE_EXPECTATIONS = {
    "filename": DEFAULT_DATASET_FILENAME,
    "expected_rows": 1470,
    "expected_columns": 35,
    "expected_target_yes": 237,
    "expected_target_no": 1233,
}

# ---------------------------------------------------------------------------
# Phase 2 Machine Learning Configuration
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
PRIMARY_RANKING_METRIC = "average_precision"
DEFAULT_THRESHOLD = 0.50

# Illustrative presentation risk bands (distinct from the binary decision threshold).
RISK_BANDS = {
    "low_max": 0.30,
    "moderate_max": 0.60,
    "labels": {
        "low": "Low",
        "moderate": "Moderate",
        "high": "High",
    },
}

# ---------------------------------------------------------------------------
# Visual Identity Constants (Dark Navy + Indigo Palette)
# ---------------------------------------------------------------------------
THEME_COLORS = {
    "navy_bg": "#0B1120",
    "surface_bg": "#111827",
    "card_bg": "#162033",
    "border": "#26324A",
    "indigo_primary": "#6366F1",
    "indigo_light": "#818CF8",
    "text_primary": "#F8FAFC",
    "text_secondary": "#94A3B8",
    "retained_teal": "#2DD4BF",
    "attrition_coral": "#F43F5E",
    "warning_amber": "#F59E0B",
}
