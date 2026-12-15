
import numpy as np

from rag import embeddings


class FakeEmbedding:
    def __init__(self, values):
        self.values = values


class FakeResponse:
    def __init__(self, embeddings):
        self.embeddings = embeddings


class FakeConfig:
    def __init__(self, task_type, output_dimensionality):
        self.task_type = task_type
        self.output_dimensionality = output_dimensionality


class FakeClient:
    def __init__(self, api_key):
        self.api_key = api_key
        self.calls = []
        self.models = self

    def embed_content(self, model, contents, config):
        self.calls.append({
            "model": model,
            "contents": contents,
            "config": config
        })

        vectors = []

        for _ in contents:
            vector = [0.0] * 768
            vector[0] = 3.0
            vector[1] = 4.0
            vectors.append(FakeEmbedding(vector))

        return FakeResponse(vectors)


def setup_mock(monkeypatch):
    clients = []

    def fake_client(api_key):
        client = FakeClient(api_key)
        clients.append(client)
        return client

    monkeypatch.setattr(embeddings.genai, "Client", fake_client)
    monkeypatch.setattr(embeddings.types, "EmbedContentConfig", FakeConfig)

    return clients


def test_embed_texts(monkeypatch):
    setup_mock(monkeypatch)

    vectors = embeddings.embed_texts(
        ["متن اول", "متن دوم"],
        "fake-api-key",
        "RETRIEVAL_QUERY"
    )

    assert vectors.shape == (2, 768)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_embed_texts_empty():
    vectors = embeddings.embed_texts(
        [],
        "fake-api-key",
        "RETRIEVAL_QUERY"
    )

    assert vectors.shape == (0, 768)
    assert vectors.dtype == np.float32


def test_embed_texts_batching(monkeypatch):
    clients = setup_mock(monkeypatch)

    texts = [f"text {i}" for i in range(17)]

    vectors = embeddings.embed_texts(
        texts,
        "fake-api-key",
        "RETRIEVAL_DOCUMENT"
    )

    client = clients[0]

    assert len(client.calls) == 2
    assert len(client.calls[0]["contents"]) == 16
    assert len(client.calls[1]["contents"]) == 1
    assert vectors.shape == (17, 768)


def test_embedding_configuration(monkeypatch):
    clients = setup_mock(monkeypatch)

    embeddings.embed_texts(
        ["متن آزمایشی"],
        "fake-api-key",
        "RETRIEVAL_QUERY"
    )

    config = clients[0].calls[0]["config"]

    assert config.task_type == "RETRIEVAL_QUERY"
    assert config.output_dimensionality == 768


def test_embedding_normalization(monkeypatch):
    setup_mock(monkeypatch)

    vectors = embeddings.embed_texts(
        ["متن آزمایشی"],
        "fake-api-key",
        "RETRIEVAL_QUERY"
    )

    assert np.isclose(np.linalg.norm(vectors[0]), 1.0)
    assert np.isclose(vectors[0][0], 0.6)
    assert np.isclose(vectors[0][1], 0.8)
