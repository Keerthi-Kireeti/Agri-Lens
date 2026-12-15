from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def client(tmp_path: Path):
    app = create_app(
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        model_path=ROOT / "models" / "agri_fusion.joblib",
        report_path=ROOT / "reports" / "model_evaluation.json",
        upload_dir=tmp_path / "uploads",
    )
    with TestClient(app) as test_client:
        yield test_client
