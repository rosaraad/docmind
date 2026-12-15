import pytest

from rag import generation


class FakeResponse:
    def __init__(self, text):
        self.text = text


class FakeClient:
    def __init__(self, api_key, response_text="پاسخ آزمایشی"):
        self.api_key = api_key
        self.response_text = response_text
        self.models = self
        self.calls = []

    def generate_content(self, model, contents):
        self.calls.append({
            "model": model,
            "contents": contents
        })

        return FakeResponse(self.response_text)


@pytest.fixture
def mock_client(monkeypatch):
    clients = []

    def fake_client(api_key):
        client = FakeClient(api_key)
        clients.append(client)
        return client

    monkeypatch.setattr(generation.genai, "Client", fake_client)

    return clients


@pytest.fixture
def sample_references():
    return [
        {
            "text": "پاریس پایتخت کشور فرانسه است.",
            "file_name": "france.pdf",
            "page": 1
        },
        {
            "text": "زبان رسمی فرانسه فرانسوی است.",
            "file_name": "france.pdf",
            "page": 2
        }
    ]


def test_generate_answer(mock_client, sample_references):
    answer = generation.generate_answer(
        "پایتخت فرانسه چیست؟",
        sample_references,
        "fake-api-key"
    )

    assert answer == "پاسخ آزمایشی"


def test_generate_answer_empty_references():
    answer = generation.generate_answer(
        "پایتخت فرانسه چیست؟",
        [],
        "fake-api-key"
    )

    assert answer == generation.NO_ANSWER_MESSAGE


def test_generate_answer_prompt_content(mock_client, sample_references):
    generation.generate_answer(
        "پایتخت فرانسه چیست؟",
        sample_references,
        "fake-api-key"
    )

    prompt = mock_client[0].calls[0]["contents"]

    assert "پایتخت فرانسه چیست؟" in prompt
    assert "پاریس پایتخت کشور فرانسه است." in prompt
    assert "france.pdf" in prompt
    assert "صفحه: 1" in prompt


def test_generate_answer_model(mock_client, sample_references):
    generation.generate_answer(
        "پایتخت فرانسه چیست؟",
        sample_references,
        "fake-api-key"
    )

    assert mock_client[0].calls[0]["model"] == generation.GENERATION_MODEL


def test_generate_answer_empty_response(monkeypatch, sample_references):
    def fake_client(api_key):
        return FakeClient(api_key, response_text=None)

    monkeypatch.setattr(generation.genai, "Client", fake_client)

    answer = generation.generate_answer(
        "پایتخت فرانسه چیست؟",
        sample_references,
        "fake-api-key"
    )

    assert answer == "پاسخی از مدل دریافت نشد."


def test_generate_answer_whitespace_response(monkeypatch, sample_references):
    def fake_client(api_key):
        return FakeClient(api_key, response_text="   ")

    monkeypatch.setattr(generation.genai, "Client", fake_client)

    answer = generation.generate_answer(
        "پایتخت فرانسه چیست؟",
        sample_references,
        "fake-api-key"
    )

    assert answer == ""


def test_generate_answer_api_error(monkeypatch, sample_references):
    def fake_client(api_key):
        client = FakeClient(api_key)

        def generate_content(model, contents):
            raise RuntimeError("Gemini API Error")

        client.models.generate_content = generate_content

        return client

    monkeypatch.setattr(generation.genai, "Client", fake_client)

    with pytest.raises(RuntimeError, match="Gemini API Error"):
        generation.generate_answer(
            "پایتخت فرانسه چیست؟",
            sample_references,
            "fake-api-key"
        )
