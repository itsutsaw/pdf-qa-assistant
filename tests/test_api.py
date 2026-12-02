from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from google.genai import errors
import pytest

import api
from rag import Citation, GroundedAnswer
from test_rag import StubModel, TopicEmbeddings

SAMPLE = Path(__file__).parents[1] / "examples" / "sample_handbook.pdf"
ANSWER = GroundedAnswer(supported=True, answer="Employees receive 20 days of annual leave.",
                        citations=[Citation(source_id=1, quote="20 days of paid annual leave")])


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    api.documents.clear()
    with patch("providers.GeminiEmbeddings", return_value=TopicEmbeddings()), \
         patch("providers.make_model", return_value=StubModel(ANSWER)):
        yield TestClient(api.app)


def upload_sample(client):
    return client.post("/upload", files={"file": ("sample_handbook.pdf", SAMPLE.read_bytes(), "application/pdf")})


def test_upload_then_ask_returns_answer_with_page_citation(client):
    uploaded = upload_sample(client)
    assert uploaded.status_code == 200
    body = uploaded.json()
    assert (body["pages"], body["passages"], body["skipped_pages"]) == (3, 3, [])
    asked = client.post("/ask", json={"document_id": body["document_id"],
                                      "question": "How much annual leave do employees receive?"})
    assert asked.status_code == 200
    assert "20 days" in asked.json()["answer"]
    assert asked.json()["sources"] == [{"page": 1, "quote": "20 days of paid annual leave"}]


def test_invalid_pdf_is_a_client_error(client):
    response = client.post("/upload", files={"file": ("bad.pdf", b"not a PDF", "application/pdf")})
    assert response.status_code == 400
    assert "PDF" in response.json()["detail"]


@pytest.mark.parametrize("payload,status", [
    ({"document_id": "missing", "question": "Anything?"}, 404),
    ({"document_id": "missing", "question": "   "}, 400),
    ({"document_id": "missing", "question": "x" * 2001}, 422),
])
def test_ask_rejects_bad_requests(client, payload, status):
    assert client.post("/ask", json=payload).status_code == status


def test_missing_server_key_is_reported(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    assert upload_sample(client).status_code == 503


def test_gemini_quota_error_is_a_bad_gateway_without_raw_details(client):
    quota = errors.ClientError(429, {"error": {"message": "secret raw response"}})
    with patch.object(TopicEmbeddings, "embed_documents", side_effect=quota):
        response = upload_sample(client)
    assert response.status_code == 502
    assert "quota" in response.json()["detail"]
    assert "secret raw response" not in response.text


def test_oldest_document_is_dropped_past_the_memory_limit(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_DOCUMENTS", 2)
    ids = [upload_sample(client).json()["document_id"] for _ in range(3)]
    assert list(api.documents) == ids[1:]
