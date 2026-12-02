# Legacy Project Audit — AttritionAI (Project ID: 104)

- **Workspace:** `Employee-Attrition-Predictor`
- **Audit Scope:** Complete inspection of pre-rebuild repository files and git metadata (read-only)
- **Git Branch Inspected:** `main` (2 commits prior to Phase 1 rebuild: `2ca0e19`, `ff9e0d3`)

## 1. Original Project State Summary

Before the Phase 1 rebuild, the repository was in an early Week 1 documentation-and-data-only state rather than a working application:

- **Existing Dataset:** `data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv` was already present in the canonical raw data location.
- **Existing Academic Deliverable:** `data/Week1_Dataset_Analysis.docx` provided a thorough Week 1 dataset analysis report for B.Tech Computer Science (AI/ML) Mini-Project (Academic Year 2026-27).
- **Existing Documentation:** `README.md` described an aspirational project structure and ML workflow, but none of its referenced code directories, notebooks, models, or application files existed.
- **Missing Implementation Artifacts:** Zero Python source files, zero Streamlit application files, no `requirements.txt`, no `.gitignore`, no `.venv`, no `.streamlit/config.toml`, no tests, and no saved models existed.

## 2. Resource Recovery Classification Matrix

| Resource / File | Original Purpose | Verified Condition | Classification | Justification |
|---|---|---|---|---|
| `data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv` | Primary IBM HR Attrition dataset | Valid, unmodified CSV (227,977 bytes, 1,470 rows x 35 cols) | **KEEP** | Already in canonical `data/raw/` path; matches IBM reference schema. |
| `data/Week1_Dataset_Analysis.docx` | Academic Week 1 dataset report | Complete, accurate analysis matching CSV statistics | **KEEP** | Valid academic deliverable; preserved untouched in `data/`. |
| `README.md` (original) | Project overview & planned layout | Outdated paths (`app/app.py`, `data/employee_data.csv`) | **ARCHIVE** / **REBUILD** | Original preserved in `legacy_archive/README.legacy.md`; active `README.md` rebuilt to match actual architecture. |
| `.git/` | Version control metadata | Clean repository on `main` | **IGNORE** | Never modified; read-only inspection only under Git safety rules. |

## 3. Architectural, Dependency & ML Methodology Findings

1. **Path & Structure Mismatches:** The legacy `README.md` referenced `data/employee_data.csv`, `app/app.py`, `images/graphs/`, `results/`, and `models/attrition_model.pkl`, none of which existed on disk, and conflicted with the canonical root `app.py` and `data/raw/` layout.
2. **Missing Environment Manifest:** No `requirements.txt` or virtual environment existed; the host had only a Microsoft Store Python 3.13.14 interpreter with no ML/UI packages (`streamlit`, `scikit-learn`, `pandas`, `shap`, `plotly`, `pytest`) installed.
3. **ML Methodology Guardrails Identified for Later Phases:**
   - Class imbalance (~16.12% `Yes` vs ~83.88% `No`) requires stratified splitting and imbalance-aware metrics (Precision, Recall, F1, ROC-AUC, PR-AUC).
   - Constant columns (`EmployeeCount`, `Over18`, `StandardHours`) and identifier column (`EmployeeNumber`) must be excluded in preprocessing pipelines without modifying the raw CSV.
   - All encoding, scaling, and resampling (if used) must be fit exclusively on training splits to prevent data leakage.
4. **No Legacy Code Debt:** Because no legacy Python scripts, notebooks, or saved `.pkl` models existed, no broken imports, hardcoded local paths in code, or potentially leaked pre-trained models needed repair—enabling a clean, modular Phase 1 foundation from scratch.
