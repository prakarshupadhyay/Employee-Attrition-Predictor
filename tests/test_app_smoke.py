"""Automated smoke tests for the Phase 1 Streamlit foundation app."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

import config


def test_streamlit_app_renders_without_exceptions() -> None:
    """Verify app.py executes cleanly and renders dataframes and charts."""
    at = AppTest.from_file(str(config.BASE_DIR / "app.py"), default_timeout=20)
    at.run()

    assert not at.exception
    assert len(at.dataframe) >= 2
    assert len(at.error) == 0


def test_streamlit_app_handles_missing_dataset_gracefully(
    monkeypatch, tmp_path: Path
) -> None:
    """Verify missing dataset shows an error banner instead of crashing."""
    import streamlit as st

    st.cache_data.clear()
    missing_path = tmp_path / "missing.csv"
    monkeypatch.setattr(config, "RAW_DATASET_PATH", missing_path)

    at = AppTest.from_file(str(config.BASE_DIR / "app.py"), default_timeout=20)
    at.run()

    assert not at.exception
    assert len(at.error) == 1
    assert "Unable to load the employee attrition dataset" in at.error[0].value
