FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AGRI_DATABASE_URL=sqlite:////app/data/agri_classifier.db \
    AGRI_MODEL_PATH=/app/models/agri_fusion.joblib \
    AGRI_REPORT_PATH=/app/reports/model_evaluation.json \
    AGRI_UPLOAD_DIR=/app/uploads

WORKDIR /app
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt \
    && useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data /app/uploads \
    && chown -R appuser:appuser /app

COPY --chown=appuser:appuser . .
USER appuser

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
