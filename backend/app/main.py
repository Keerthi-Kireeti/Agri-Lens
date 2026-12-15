from __future__ import annotations

import io
import json
import logging
import os
import re
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, inspect, or_, select
from sqlalchemy.orm import Session

from backend.app.config import MAX_TEXT_CHARS, MAX_UPLOAD_MB, MODEL_PATH, REPORT_PATH, ROOT, UPLOAD_DIR
from backend.app.database import Base, ClassificationRecord, DocumentRecord, make_engine, make_session_factory
from ml.train import classify_text

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger("agrilens")


class TextPayload(BaseModel):
    text: str = Field(min_length=2, max_length=MAX_TEXT_CHARS)

    @field_validator("text")
    @classmethod
    def text_must_contain_content(cls, value: str) -> str:
        if len(value.strip()) < 2:
            raise ValueError("Enter at least two non-space characters.")
        return value


def serialize_datetime(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat()


def classification_payload(record: ClassificationRecord, document_name: str | None = None) -> dict[str, Any]:
    topics = list(record.predicted_topics or [])
    legacy_wheat_record = not topics and bool(set(record.probabilities or {}) & {"Wheat relevant", "Other topic"})
    label = ", ".join(topics) if topics else ("Legacy wheat model result" if legacy_wheat_record else "Needs review")
    return {
        "id": record.id,
        "created_at": serialize_datetime(record.created_at),
        "label_id": record.predicted_label,
        "label": label,
        "topics": topics,
        "legacy_model_record": legacy_wheat_record,
        "confidence": record.confidence,
        "probabilities": record.probabilities,
        "fusion_weights": record.fusion_weights,
        "text_preview": record.text[:220],
        "document_id": record.document_id,
        "document_name": document_name,
    }


def document_payload(record: DocumentRecord, include_excerpt: bool = False) -> dict[str, Any]:
    payload = {
        "id": record.id,
        "name": record.original_name,
        "media_type": record.media_type,
        "byte_size": record.byte_size,
        "text_length": len(record.extracted_text),
        "created_at": serialize_datetime(record.created_at),
    }
    if include_excerpt:
        payload["text"] = record.extracted_text
    return payload


def extract_document_text(filename: str, content: bytes) -> tuple[str, str]:
    extension = Path(filename).suffix.casefold()
    if extension not in {".txt", ".pdf", ".docx"}:
        raise HTTPException(status_code=415, detail="Upload a .txt, .pdf, or .docx file.")
    try:
        if extension == ".txt":
            try:
                text = content.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = content.decode("cp1252")
            media_type = "text/plain"
        elif extension == ".pdf":
            import pymupdf

            with pymupdf.open(stream=content, filetype="pdf") as document:
                text = "\n".join(page.get_text("text") for page in document)
            media_type = "application/pdf"
        else:
            from docx import Document

            document = Document(io.BytesIO(content))
            text = "\n".join(paragraph.text for paragraph in document.paragraphs)
            media_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    except HTTPException:
        raise
    except Exception as exc:
        logger.info("Could not extract text from uploaded %s: %s", extension, exc)
        raise HTTPException(status_code=422, detail="This file could not be read. Check that it is a valid, text-based document.") from exc
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) < 2:
        raise HTTPException(status_code=422, detail="No readable text was found in this document.")
    if len(text) > MAX_TEXT_CHARS:
        raise HTTPException(status_code=413, detail=f"Extracted text exceeds the {MAX_TEXT_CHARS:,} character limit.")
    return text, media_type


def read_report(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"available": False, "message": "Run `python -m ml.train` to generate the evaluation report."}
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        report["available"] = True
        return report
    except (OSError, json.JSONDecodeError):
        logger.exception("Could not read evaluation report %s", path)
        return {"available": False, "message": "The evaluation report is unreadable. Run the training command again."}


def create_app(
    database_url: str | None = None,
    model_path: Path | None = None,
    report_path: Path | None = None,
    upload_dir: Path | None = None,
) -> FastAPI:
    selected_model_path = model_path or MODEL_PATH
    selected_report_path = report_path or REPORT_PATH
    selected_upload_dir = upload_dir or UPLOAD_DIR
    engine = make_engine(database_url)
    session_factory = make_session_factory(engine)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        Base.metadata.create_all(engine)
        # Upgrade history databases created by the previous single-label model.
        # SQLAlchemy create_all creates new tables but does not add columns to an
        # existing SQLite table.
        if engine.dialect.name == "sqlite":
            columns = {column["name"] for column in inspect(engine).get_columns("classification_history")}
            if "predicted_topics" not in columns:
                with engine.begin() as connection:
                    connection.exec_driver_sql(
                        "ALTER TABLE classification_history ADD COLUMN predicted_topics JSON NOT NULL DEFAULT '[]'"
                    )
        selected_model = None
        if selected_model_path.exists():
            try:
                selected_model = joblib.load(selected_model_path)
            except Exception:
                logger.exception("Unable to load model at %s", selected_model_path)
        app.state.model = selected_model
        app.state.session_factory = session_factory
        app.state.upload_dir = selected_upload_dir
        app.state.report_path = selected_report_path
        app.state.model_path = selected_model_path
        yield
        engine.dispose()

    app = FastAPI(
        title="AgriLens | Agricultural Text Intelligence",
        description="Multi-label agricultural topic classification with sample-dependent feature fusion, document search, and weak-label evaluation metrics.",
        version="2.0.0",
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(ROOT / "backend" / "static" / "index.html")

    app.mount("/static", StaticFiles(directory=ROOT / "backend" / "static"), name="static")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model_ready": getattr(app.state, "model", None) is not None, "model_version": getattr(app.state, "model", None) and app.state.model.get("model_version")}

    def require_model() -> dict[str, Any]:
        model = getattr(app.state, "model", None)
        if model is None:
            raise HTTPException(status_code=503, detail="The classifier is not trained yet. Run `python -m ml.train` and restart the app.")
        return model

    def persist_classification(session: Session, analysis: dict[str, Any], source_text: str, document_id: str | None = None) -> ClassificationRecord:
        record = ClassificationRecord(
            id=str(uuid.uuid4()), document_id=document_id, text=source_text,
            predicted_label=analysis["label_id"], confidence=analysis["confidence"],
            predicted_topics=analysis["topics"],
            probabilities=analysis["probabilities"], fusion_weights=analysis["fusion_weights"],
            created_at=datetime.now(timezone.utc),
        )
        session.add(record)
        session.commit()
        session.refresh(record)
        return record

    @app.post("/api/classify")
    def classify(payload: TextPayload) -> dict[str, Any]:
        analysis = classify_text(require_model(), payload.text)
        with app.state.session_factory() as session:
            record = persist_classification(session, analysis, payload.text)
        return {**analysis, "id": record.id, "created_at": serialize_datetime(record.created_at), "source_type": "text"}

    @app.post("/api/feature-analysis")
    def feature_analysis(payload: TextPayload) -> dict[str, Any]:
        return classify_text(require_model(), payload.text)

    @app.post("/api/documents")
    async def upload_document(file: UploadFile = File(...)) -> dict[str, Any]:
        name = Path(file.filename or "document").name
        if not name or name.startswith("."):
            raise HTTPException(status_code=400, detail="The uploaded file needs a valid filename.")
        content = await file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
        if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(status_code=413, detail=f"File size exceeds the {MAX_UPLOAD_MB} MB upload limit.")
        text, media_type = extract_document_text(name, content)
        model = require_model()
        analysis = classify_text(model, text)
        document_id = str(uuid.uuid4())
        extension = Path(name).suffix.casefold()
        stored_name = f"{document_id}{extension}"
        upload_dir: Path = app.state.upload_dir
        upload_dir.mkdir(parents=True, exist_ok=True)
        destination = upload_dir / stored_name
        destination.write_bytes(content)
        try:
            with app.state.session_factory() as session:
                document = DocumentRecord(
                    id=document_id, original_name=name[:255], stored_name=stored_name,
                    media_type=media_type, byte_size=len(content), extracted_text=text,
                    created_at=datetime.now(timezone.utc),
                )
                session.add(document)
                session.flush()
                record = persist_classification(session, analysis, text, document_id=document_id)
                session.refresh(document)
        except Exception:
            destination.unlink(missing_ok=True)
            logger.exception("Could not save uploaded document %s", name)
            raise HTTPException(status_code=500, detail="The document was read but could not be saved.")
        return {"document": document_payload(document), "classification": {**analysis, "id": record.id, "created_at": serialize_datetime(record.created_at), "source_type": "document", "document_id": document_id}}

    @app.get("/api/history")
    def history(q: str = Query(default="", max_length=120), limit: int = Query(default=100, ge=1, le=250)) -> dict[str, Any]:
        with app.state.session_factory() as session:
            statement = select(ClassificationRecord).order_by(ClassificationRecord.created_at.desc()).limit(limit)
            if q.strip():
                statement = select(ClassificationRecord).where(ClassificationRecord.text.ilike(f"%{q.strip()}%")).order_by(ClassificationRecord.created_at.desc()).limit(limit)
            rows = session.scalars(statement).all()
            names = {}
            if rows:
                ids = [row.document_id for row in rows if row.document_id]
                if ids:
                    names = {item.id: item.original_name for item in session.scalars(select(DocumentRecord).where(DocumentRecord.id.in_(ids))).all()}
        return {"items": [classification_payload(row, names.get(row.document_id)) for row in rows], "count": len(rows)}

    @app.get("/api/documents")
    def documents(q: str = Query(default="", max_length=120), limit: int = Query(default=100, ge=1, le=250)) -> dict[str, Any]:
        with app.state.session_factory() as session:
            statement = select(DocumentRecord).order_by(DocumentRecord.created_at.desc()).limit(limit)
            if q.strip():
                needle = f"%{q.strip()}%"
                statement = select(DocumentRecord).where(or_(DocumentRecord.original_name.ilike(needle), DocumentRecord.extracted_text.ilike(needle))).order_by(DocumentRecord.created_at.desc()).limit(limit)
            rows = session.scalars(statement).all()
        return {"items": [document_payload(row) for row in rows], "count": len(rows)}

    @app.get("/api/documents/{document_id}")
    def get_document(document_id: str) -> dict[str, Any]:
        with app.state.session_factory() as session:
            document = session.get(DocumentRecord, document_id)
            if document is None:
                raise HTTPException(status_code=404, detail="Document not found.")
            return document_payload(document, include_excerpt=True)

    @app.get("/api/documents/{document_id}/download")
    def download_document(document_id: str) -> FileResponse:
        with app.state.session_factory() as session:
            document = session.get(DocumentRecord, document_id)
            if document is None:
                raise HTTPException(status_code=404, detail="Document not found.")
            path = app.state.upload_dir / document.stored_name
            if not path.is_file():
                raise HTTPException(status_code=404, detail="The stored file is missing.")
            return FileResponse(path, media_type=document.media_type, filename=document.original_name)

    @app.get("/api/search")
    def search(q: str = Query(min_length=2, max_length=120), limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
        needle = f"%{q.strip()}%"
        with app.state.session_factory() as session:
            documents_found = session.scalars(
                select(DocumentRecord).where(or_(DocumentRecord.original_name.ilike(needle), DocumentRecord.extracted_text.ilike(needle))).order_by(DocumentRecord.created_at.desc()).limit(limit)
            ).all()
            history_found = session.scalars(
                select(ClassificationRecord).where(ClassificationRecord.text.ilike(needle)).order_by(ClassificationRecord.created_at.desc()).limit(limit)
            ).all()
        return {
            "query": q,
            "documents": [document_payload(item) for item in documents_found],
            "classifications": [classification_payload(item) for item in history_found],
        }

    @app.get("/api/model")
    def model_report() -> dict[str, Any]:
        report = read_report(app.state.report_path)
        report["model_ready"] = getattr(app.state, "model", None) is not None
        return report

    @app.get("/api/report")
    def markdown_report() -> FileResponse:
        path = selected_report_path.with_suffix(".md")
        if not path.is_file():
            raise HTTPException(status_code=404, detail="The generated report is not available yet. Run `python -m ml.train`.")
        return FileResponse(path, media_type="text/markdown; charset=utf-8", filename=path.name)

    @app.get("/api/overview")
    def overview() -> dict[str, Any]:
        with app.state.session_factory() as session:
            total = session.scalar(select(func.count()).select_from(ClassificationRecord)) or 0
            document_count = session.scalar(select(func.count()).select_from(DocumentRecord)) or 0
            average = session.scalar(select(func.avg(ClassificationRecord.confidence)))
            recent = session.scalars(select(ClassificationRecord).order_by(ClassificationRecord.created_at.desc()).limit(6)).all()
            topic_rows = session.scalars(select(ClassificationRecord.predicted_topics)).all()
        category_names = list(getattr(app.state, "model", {}).get("labels", {}).values()) if getattr(app.state, "model", None) else []
        topic_counts = {name: 0 for name in category_names}
        for predicted_topics in topic_rows:
            for topic in set(predicted_topics or []):
                if topic in topic_counts:
                    topic_counts[topic] += 1
        return {
            "total_classifications": total,
            "topic_counts": topic_counts,
            "document_count": document_count,
            "average_confidence": round(float(average or 0.0), 4),
            "recent": [classification_payload(record) for record in recent],
        }

    @app.get("/api/retrieval")
    def retrieval(q: str = Query(min_length=2, max_length=120), limit: int = Query(default=12, ge=1, le=100)) -> dict[str, Any]:
        needle = f"%{q.strip()}%"
        with app.state.session_factory() as session:
            rows = session.scalars(
                select(DocumentRecord).where(DocumentRecord.extracted_text.ilike(needle)).order_by(DocumentRecord.created_at.desc()).limit(limit)
            ).all()
        results = []
        for item in rows:
            position = item.extracted_text.casefold().find(q.casefold())
            start = max(0, position - 110)
            excerpt = item.extracted_text[start:start + 280]
            results.append({**document_payload(item), "excerpt": excerpt, "download_url": f"/api/documents/{item.id}/download"})
        return {"query": q, "items": results, "count": len(results)}

    return app


app = create_app()
