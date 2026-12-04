"""Make the src/ folder importable for the tests (the code lives in src/kneeguard)."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import pytest


@pytest.fixture(autouse=True)
def _write_reports_to_tmp(tmp_path, monkeypatch):
    """Tests write session CSV/TXT/PDF files to a temp folder, never into data/."""
    from kneeguard import storage, pdf_report
    monkeypatch.setattr(storage, "DATA_SESSIONS_DIR", str(tmp_path / "sessions"))
    monkeypatch.setattr(storage, "DATA_REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setattr(pdf_report, "DATA_REPORTS_DIR", str(tmp_path / "reports"))
