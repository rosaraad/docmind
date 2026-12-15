import numpy as np
import pytest

from rag import retrieval


@pytest.fixture
def sample_chunks():
    return [
        {
            "text": "پاریس پایتخت کشور فرانسه است.",
            "file_name": "france.pdf",
            "page": 1
        },
        {
            "text": "برلین پایتخت کشور آلمان است.",
            "file_name": "germany.pdf",
            "page": 2
        },
        {
            "text": "رم پایتخت کشور ایتالیا است.",
            "file_name": "italy.pdf",
            "page": 3
        }
    ]


@pytest.fixture
def mock_embeddings(monkeypatch):
    vectors = {
        "پاریس پایتخت کشور فرانسه است.": [1.0, 0.0, 0.0],
        "برلین پایتخت کشور آلمان است.": [0.0, 1.0, 0.0],
        "رم پایتخت کشور ایتالیا است.": [0.0, 0.0, 1.0],
        "پایتخت فرانسه چیست؟": [0.9, 0.1, 0.0]
    }

    calls = []

    def fake_embed_texts(texts, api_key, task_type):
        calls.append({
            "texts": texts,
            "api_key": api_key,
            "task_type": task_type
        })

        return np.array(
            [vectors[text] for text in texts],
            dtype="float32"
        )

    monkeypatch.setattr(
        retrieval,
        "embed_texts",
        fake_embed_texts
    )

    return calls


def test_retrieve_chunks(sample_chunks, mock_embeddings):
    results = retrieval.retrieve_chunks(
        "پایتخت فرانسه چیست؟",
        sample_chunks,
        "fake-api-key",
        top_k=2
    )

    assert len(results) == 2
    assert results[0]["text"] == "پاریس پایتخت کشور فرانسه است."


def test_retrieval_order(sample_chunks, mock_embeddings):
    results = retrieval.retrieve_chunks(
        "پایتخت فرانسه چیست؟",
        sample_chunks,
        "fake-api-key",
        top_k=3
    )

    assert results[0]["similarity"] >= results[1]["similarity"]
    assert results[1]["similarity"] >= results[2]["similarity"]


def test_top_k_limit(sample_chunks, mock_embeddings):
    results = retrieval.retrieve_chunks(
        "پایتخت فرانسه چیست؟",
        sample_chunks,
        "fake-api-key",
        top_k=1
    )

    assert len(results) == 1


def test_top_k_greater_than_chunks(sample_chunks, mock_embeddings):
    results = retrieval.retrieve_chunks(
        "پایتخت فرانسه چیست؟",
        sample_chunks,
        "fake-api-key",
        top_k=10
    )

    assert len(results) == len(sample_chunks)


def test_retrieval_metadata(sample_chunks, mock_embeddings):
    results = retrieval.retrieve_chunks(
        "پایتخت فرانسه چیست؟",
        sample_chunks,
        "fake-api-key",
        top_k=1
    )

    result = results[0]

    assert result["file_name"] == "france.pdf"
    assert result["page"] == 1


def test_similarity_score(sample_chunks, mock_embeddings):
    results = retrieval.retrieve_chunks(
        "پایتخت فرانسه چیست؟",
        sample_chunks,
        "fake-api-key",
        top_k=3
    )

    assert all(0 <= result["similarity"] <= 100 for result in results)
    assert results[0]["similarity"] == 90.0


def test_retrieval_rank(sample_chunks, mock_embeddings):
    results = retrieval.retrieve_chunks(
        "پایتخت فرانسه چیست؟",
        sample_chunks,
        "fake-api-key",
        top_k=3
    )

    assert [result["rank"] for result in results] == [1, 2, 3]


def test_empty_chunks():
    with pytest.raises(
        ValueError,
        match="هیچ متنی برای بازیابی وجود ندارد."
    ):
        retrieval.retrieve_chunks(
            "سؤال آزمایشی",
            [],
            "fake-api-key"
        )
