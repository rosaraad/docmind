import pymupdf
import numpy as np
import pytest

from rag.pdf_processing import extract_pdf_pages
from rag.chunking import chunk_pages
from rag import retrieval, generation


class FakeResponse:
    def __init__(self, text):
        self.text = text


class FakeGenerationClient:
    def __init__(self, api_key):
        self.api_key = api_key
        self.models = self

    def generate_content(self, model, contents):
        return FakeResponse("پاریس پایتخت کشور فرانسه است.")


@pytest.fixture
def sample_pdf():
    document = pymupdf.open()
    page = document.new_page()

    page.insert_text(
        (50, 50),
        "Paris is the capital of France. France is located in Europe."
    )

    pdf_data = document.tobytes()
    document.close()

    return [
        {
            "name": "france.pdf",
            "data": pdf_data
        }
    ]


@pytest.fixture
def mock_external_services(monkeypatch):
    def fake_embed_texts(texts, api_key, task_type):
        return np.array(
            [[1.0, 0.0, 0.0] for _ in texts],
            dtype="float32"
        )

    monkeypatch.setattr(
        retrieval,
        "embed_texts",
        fake_embed_texts
    )

    monkeypatch.setattr(
        generation.genai,
        "Client",
        FakeGenerationClient
    )


def test_complete_rag_pipeline(sample_pdf, mock_external_services):
    pages = extract_pdf_pages(sample_pdf)

    assert len(pages) == 1
    assert pages[0]["file_name"] == "france.pdf"
    assert pages[0]["page"] == 1
    assert "Paris is the capital of France." in pages[0]["text"]

    chunks = chunk_pages(pages)

    assert len(chunks) > 0
    assert "Paris is the capital of France." in chunks[0]["text"]

    references = retrieval.retrieve_chunks(
        question="پایتخت کشور فرانسه چیست؟",
        chunks=chunks,
        api_key="fake-api-key",
        top_k=3
    )

    assert len(references) > 0
    assert "Paris is the capital of France." in references[0]["text"]
    assert references[0]["file_name"] == "france.pdf"
    assert references[0]["page"] == 1
    assert references[0]["similarity"] == 100.0

    answer = generation.generate_answer(
        question="پایتخت کشور فرانسه چیست؟",
        references=references,
        api_key="fake-api-key"
    )

    assert answer == "پاریس پایتخت کشور فرانسه است."


def test_pipeline_with_empty_pdf():
    document = pymupdf.open()
    document.new_page()

    pdf_data = document.tobytes()
    document.close()

    pdf_files = [
        {
            "name": "empty.pdf",
            "data": pdf_data
        }
    ]

    pages = extract_pdf_pages(pdf_files)
    chunks = chunk_pages(pages)

    assert pages == []
    assert chunks == []
