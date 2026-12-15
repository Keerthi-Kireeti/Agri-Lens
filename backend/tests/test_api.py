from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

import pyarrow.parquet as pq
from docx import Document
import pymupdf


ROOT = Path(__file__).resolve().parents[2]
TEST_DATA = ROOT / "data" / "raw" / "test-00000-of-00001.parquet"


@lru_cache(maxsize=1)
def official_examples() -> dict[int, str]:
    rows = pq.read_table(TEST_DATA, columns=["chunk_text", "label"]).to_pylist()
    examples = {}
    for row in rows:
        text = (row["chunk_text"] or "").strip()
        if row["label"] not in examples and text:
            examples[int(row["label"])] = text
        if len(examples) == 2:
            break
    return examples


def test_health_static_dashboard_and_measured_model_report(client):
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["model_ready"] is True
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    report = client.get("/api/model").json()
    assert report["available"] is True
    assert report["split_counts"] == {"train": 3622, "validation": 759, "test": 762}
    assert set(report["test_metrics"]) == {
        "contextual_logistic", "contextual_complement_nb", "contextual_linear_svm",
        "keyword_logistic", "statistical_random_forest", "dynamic_fusion",
    }
    assert client.get("/api/report").status_code == 200


def test_both_source_categories_classify_with_real_fusion_and_history(client):
    examples = official_examples()
    assert set(examples) == {0, 1}
    responses = []
    for source_label in (0, 1):
        response = client.post("/api/classify", json={"text": examples[source_label]})
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["label_id"] in (0, 1)
        assert set(result["probabilities"]) == {"Other topic", "Wheat relevant"}
        assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-5
        assert set(result["fusion_weights"]) == {"keyword", "statistical", "contextual"}
        assert abs(sum(result["fusion_weights"].values()) - 1.0) < 1e-5
        assert result["keywords"]
        assert result["statistics"]["word_count"] > 0
        responses.append(result)
    assert responses[0]["fusion_weights"] != responses[1]["fusion_weights"]

    history = client.get("/api/history").json()
    assert history["count"] == 2
    assert len({row["id"] for row in history["items"]}) == 2
    analysis_only = client.post("/api/feature-analysis", json={"text": examples[1]}).json()
    assert "fusion_weights" in analysis_only
    assert client.get("/api/history").json()["count"] == 2


def test_validation_rejects_empty_or_oversized_text(client):
    assert client.post("/api/classify", json={"text": "   "}).status_code == 422
    assert client.post("/api/classify", json={"text": "x" * 100_001}).status_code == 422
    assert client.post("/api/classify", json={"text": "ok"}).status_code == 200


def test_docx_upload_storage_search_preview_download_and_classification_history(client):
    text = official_examples()[1]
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
    assert result["classification"]["label_id"] in (0, 1)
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
    assert client.get("/api/search", params={"q": "wheat"}).status_code == 200


def test_pdf_text_extraction_and_upload(client):
    source = "Wheat contract prices moved after the harvest report."
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), source)
    original = pdf.tobytes()
    pdf.close()
    response = client.post(
        "/api/documents",
        files={"file": ("market-brief.pdf", original, "application/pdf")},
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["document"]["name"] == "market-brief.pdf"
    assert result["classification"]["text_length"] == len(source)
