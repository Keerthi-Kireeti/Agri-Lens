from __future__ import annotations

import io
from functools import lru_cache
from docx import Document
import pymupdf

from ml.pipeline import LABELS


@lru_cache(maxsize=1)
def topic_texts() -> tuple[str, str]:
    first = (
        "Maize farmers report crop disease after irregular rainfall. Soil moisture and irrigation planning "
        "are being reviewed while fertilizer costs and market prices rise."
    )
    second = (
        "Dairy cattle and poultry production face feed shortages. Livestock health officials are monitoring "
        "animal disease outbreaks and the government has announced a rural support policy."
    )
    return first, second


def test_health_dashboard_and_multilabel_evaluation_report(client):
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["model_ready"] is True
    assert health["model_version"] == "2.0.0"
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    report = client.get("/api/model").json()
    assert report["available"] is True
    assert list(report["labels"].values()) == list(LABELS.values())
    assert set(report["split_counts"]) == {"train", "validation", "test"}
    assert set(report["test_metrics"]) == {
        "contextual_logistic", "contextual_complement_nb", "contextual_linear_svm",
        "keyword_logistic", "statistical_random_forest", "dynamic_fusion",
    }
    fused = report["test_metrics"]["dynamic_fusion"]
    assert set(fused["per_topic"]) == set(LABELS.values())
    assert report["dataset"]["annotation_note"]
    assert client.get("/api/report").status_code == 200


def test_independent_topic_scores_dynamic_fusion_and_history(client):
    first, second = topic_texts()
    responses = []
    for text in (first, second):
        response = client.post("/api/classify", json={"text": text})
        assert response.status_code == 200, response.text
        result = response.json()
        assert set(result["probabilities"]) == set(LABELS.values())
        assert set(result["thresholds"]) == set(LABELS.values())
        assert all(0.0 <= score <= 1.0 for score in result["probabilities"].values())
        assert isinstance(result["topics"], list)
        assert set(result["topics"]).issubset(set(LABELS.values()))
        assert set(result["fusion_weights"]) == {"keyword", "statistical", "contextual"}
        assert abs(sum(result["fusion_weights"].values()) - 1.0) < 1e-5
        assert set(result["component_probabilities"]) == {"keyword", "statistical", "contextual"}
        assert result["keywords"]
        assert result["statistics"]["word_count"] > 0
        responses.append(result)
    assert responses[0]["fusion_weights"] != responses[1]["fusion_weights"]
    assert responses[0]["probabilities"] != responses[1]["probabilities"]

    history = client.get("/api/history").json()
    assert history["count"] == 2
    assert len({row["id"] for row in history["items"]}) == 2
    assert all(isinstance(row["topics"], list) for row in history["items"])
    analysis_only = client.post("/api/feature-analysis", json={"text": first}).json()
    assert "fusion_weights" in analysis_only
    assert client.get("/api/history").json()["count"] == 2
    topic_counts = client.get("/api/overview").json()["topic_counts"]
    assert set(topic_counts) == set(LABELS.values())


def test_validation_rejects_empty_or_oversized_text(client):
    assert client.post("/api/classify", json={"text": "   "}).status_code == 422
    assert client.post("/api/classify", json={"text": "x" * 100_001}).status_code == 422
    assert client.post("/api/classify", json={"text": "ok"}).status_code == 200


def test_docx_upload_storage_search_preview_download_and_classification_history(client):
    text = topic_texts()[1]
    word = Document()
    word.add_paragraph(text)
    buffer = io.BytesIO()
    word.save(buffer)
    original = buffer.getvalue()
    uploaded = client.post(
        "/api/documents",
        files={"file": ("field-note.docx", original, "application/octet-stream")},
    )
    assert uploaded.status_code == 200, uploaded.text
    result = uploaded.json()
    document = result["document"]
    assert document["name"] == "field-note.docx"
    assert "probabilities" in result["classification"]
    assert client.get(f"/api/documents/{document['id']}").json()["text"] == text
    assert client.get(f"/api/documents/{document['id']}/download").content == original
    assert client.get("/api/documents?q=field-note").json()["count"] == 1
    assert client.get("/api/retrieval", params={"q": text[:8]}).json()["count"] == 1
    history = client.get("/api/history").json()
    assert history["count"] == 1
    assert history["items"][0]["document_name"] == "field-note.docx"
    overview = client.get("/api/overview").json()
    assert overview["document_count"] == 1
    assert overview["total_classifications"] == 1


def test_upload_rejects_unsupported_format_and_search_can_find_document(client):
    rejected = client.post("/api/documents", files={"file": ("notes.csv", b"a,b\n1,2", "text/csv")})
    assert rejected.status_code == 415
    assert client.get("/api/documents/00000000-0000-0000-0000-000000000000").status_code == 404
    assert client.get("/api/search", params={"q": "maize"}).status_code == 200


def test_pdf_text_extraction_and_upload(client):
    source = "The maize crop had a strong harvest after rainfall and irrigation improvements."
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), source)
    original = pdf.tobytes()
    pdf.close()
    response = client.post(
        "/api/documents",
        files={"file": ("field-report.pdf", original, "application/pdf")},
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["document"]["name"] == "field-report.pdf"
    assert result["classification"]["text_length"] == len(source)
