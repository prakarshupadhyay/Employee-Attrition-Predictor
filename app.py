"""AttritionAI — Employee Attrition Intelligence (Phase 3 Multipage App).

Application shell providing unified sidebar branding, artifact health status,
and single-source navigation across all six application pages. Never triggers
model training on page load or refresh.
"""

from __future__ import annotations

import streamlit as st

import config
from src.ui_helpers import (
    inject_design_system,
    try_load_dataset,
    try_load_model_artifacts,
)

st.set_page_config(
    page_title=config.APP_TITLE,
    layout="wide",
    initial_sidebar_state="expanded",
)


def _render_sidebar_shell() -> None:
    """Render branding and live dataset/model status in the persistent sidebar."""
    df, _, _, ds_err = try_load_dataset()
    artifacts, model_err = try_load_model_artifacts()

    with st.sidebar:
        st.markdown(
            f"""
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">AttritionAI</div>
                <p class="sidebar-brand-sub">
                    Employee Attrition Intelligence · Project ID {config.PROJECT_ID}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        ds_pill = (
            '<span class="status-pill pill-ok">Ready</span>'
            if ds_err is None and df is not None
            else '<span class="status-pill pill-danger">Unavailable</span>'
        )
        ds_rows = f"{len(df):,} rows" if df is not None else "Missing"

        model_pill = (
            '<span class="status-pill pill-ok">Ready</span>'
            if model_err is None and artifacts is not None
            else '<span class="status-pill pill-warn">Unavailable</span>'
        )
        selected_algo = (
            artifacts.metadata["selected_algorithm"]
            if artifacts is not None
            else "Not loaded"
        )
        thr_text = (
            f"{artifacts.threshold_info['optimized_threshold']:.2f}"
            if artifacts is not None
            else "N/A"
        )

        st.markdown(
            f"""
            <div class="sidebar-status-box">
                <div class="status-row">
                    <span>Dataset ({ds_rows})</span>
                    {ds_pill}
                </div>
                <div class="status-row">
                    <span>Trained Model</span>
                    {model_pill}
                </div>
                <div class="status-row">
                    <span>Algorithm</span>
                    <span class="status-pill pill-accent">{selected_algo}</span>
                </div>
                <div class="status-row">
                    <span>Threshold</span>
                    <span><code>{thr_text}</code></span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    """Configure navigation across the six application pages."""
    inject_design_system()

    pages = [
        st.Page("pages/overview.py", title="Overview", default=True),
        st.Page("pages/dataset_analysis.py", title="Dataset & Analysis"),
        st.Page("pages/model_comparison.py", title="Model Comparison"),
        st.Page("pages/individual_prediction.py", title="Predict Employee"),
        st.Page("pages/batch_prediction.py", title="Batch Prediction"),
        st.Page("pages/about_project.py", title="About Project"),
    ]

    nav = st.navigation(pages, position="sidebar")
    _render_sidebar_shell()
    nav.run()


if __name__ == "__main__":
    main()
