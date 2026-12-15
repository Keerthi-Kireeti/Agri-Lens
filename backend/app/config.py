from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env", override=False)


def configured_path(variable: str, default: str) -> Path:
    value = Path(os.environ.get(variable, default))
    return value if value.is_absolute() else ROOT / value


MODEL_PATH = configured_path("AGRI_MODEL_PATH", "models/agri_fusion.joblib")
REPORT_PATH = configured_path("AGRI_REPORT_PATH", "reports/model_evaluation.json")
UPLOAD_DIR = configured_path("AGRI_UPLOAD_DIR", "uploads")
MAX_UPLOAD_MB = int(os.environ.get("AGRI_MAX_UPLOAD_MB", "10"))
MAX_TEXT_CHARS = 100_000
