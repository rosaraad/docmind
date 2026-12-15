
import pytest
import fitz
import app as app_module

from fastapi.testclient import TestClient
from app import app


@pytest.fixture
def client():
    return TestClient(app)


def create_test_pdf():
    document = fitz.open()
    page = document.new_page()
    page.insert_text((50, 50), "This is a test PDF document.")

    pdf_bytes = document.tobytes()
    document.close()

    return pdf_bytes


def test_home_page(client):
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_list_files_empty(client):
    response = client.get("/api/files")

    assert response.status_code == 200
    assert response.json() == {"files": []}


def test_upload_valid_pdf(client):
    pdf_bytes = create_test_pdf()

    response = client.post(
        "/api/upload",
        files=[
            ("files", ("sample.pdf", pdf_bytes, "application/pdf"))
        ]
    )

    assert response.status_code == 200
    assert response.json()["files"][0]["name"] == "sample.pdf"
    assert response.json()["uploaded"] == ["sample.pdf"]
    assert response.json()["duplicates"] == []


def test_upload_invalid_extension(client):
    response = client.post(
        "/api/upload",
        files=[
            ("files", ("sample.txt", b"This is not a PDF.", "text/plain"))
        ]
    )

    assert response.status_code == 200
    assert len(response.json()["errors"]) > 0
    assert len(response.json()["uploaded"]) == 0


def test_upload_duplicate_filename(client):
    pdf_bytes = create_test_pdf()

    client.post(
        "/api/upload",
        files=[
            ("files", ("sample.pdf", pdf_bytes, "application/pdf"))
        ]
    )

    response = client.post(
        "/api/upload",
        files=[
            ("files", ("sample.pdf", pdf_bytes, "application/pdf"))
        ]
    )

    assert response.status_code == 200
    assert response.json()["uploaded"] == []
    assert response.json()["duplicates"] == ["sample.pdf"]
    assert len(response.json()["files"]) == 1


def test_delete_uploaded_file(client):
    pdf_bytes = create_test_pdf()

    client.post(
        "/api/upload",
        files=[
            ("files", ("sample.pdf", pdf_bytes, "application/pdf"))
        ]
    )

    response = client.post(
        "/api/delete",
        json={"filename": "sample.pdf"}
    )

    assert response.status_code == 200
    assert response.json()["files"] == []

    files_response = client.get("/api/files")
    assert files_response.json()["files"] == []


def test_delete_nonexistent_file(client):
    response = client.post(
        "/api/delete",
        json={"filename": "unknown.pdf"}
    )

    assert response.status_code == 404
    assert "error" in response.json()


def test_ask_without_api_key(client):
    response = client.post(
        "/api/ask",
        json={"question": "What is artificial intelligence?"}
    )

    assert response.status_code == 400
    assert "Gemini API Key" in response.json()["error"]


def test_ask_without_uploaded_files(client):
    response = client.post(
        "/api/ask",
        json={"question": "What is artificial intelligence?"},
        headers={"X-Gemini-Api-Key": "fake-api-key"}
    )

    assert response.status_code == 400
    assert "PDF" in response.json()["error"]


def test_ask_success(client, monkeypatch):
    pdf_bytes = create_test_pdf()

    client.post(
        "/api/upload",
        files=[
            ("files", ("sample.pdf", pdf_bytes, "application/pdf"))
        ]
    )

    monkeypatch.setattr(
        app_module,
        "extract_pdf_pages",
        lambda pdf_files: [
            {
                "text": "Artificial intelligence enables machines to perform intelligent tasks.",
                "file_name": "sample.pdf",
                "page": 1
            }
        ]
    )

    monkeypatch.setattr(
        app_module,
        "chunk_pages",
        lambda pages: [
            {
                "text": pages[0]["text"],
                "file_name": pages[0]["file_name"],
                "page": pages[0]["page"]
            }
        ]
    )

    monkeypatch.setattr(
        app_module,
        "retrieve_chunks",
        lambda **kwargs: [
            {
                "text": "Artificial intelligence enables machines to perform intelligent tasks.",
                "file_name": "sample.pdf",
                "page": 1,
                "similarity": 95.0,
                "rank": 1
            }
        ]
    )

    monkeypatch.setattr(
        app_module,
        "generate_answer",
        lambda **kwargs: "Artificial intelligence enables machines to perform intelligent tasks."
    )

    response = client.post(
        "/api/ask",
        json={"question": "What is artificial intelligence?"},
        headers={"X-Gemini-Api-Key": "fake-api-key"}
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "Artificial intelligence enables machines to perform intelligent tasks."
    assert len(response.json()["references"]) == 1
