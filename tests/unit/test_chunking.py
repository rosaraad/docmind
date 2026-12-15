
from rag.chunking import split_sentences, chunk_pages


def test_split_sentences():
    text = "سلام. حال شما چطور است؟ من خوبم."

    sentences = split_sentences(text)

    assert len(sentences) == 3
    assert sentences[0] == "سلام."
    assert sentences[1] == "حال شما چطور است؟"
    assert sentences[2] == "من خوبم."


def test_split_sentences_empty_text():
    assert split_sentences("") == []
    assert split_sentences("   ") == []


def test_chunk_pages():
    pages = [
        {
            "text": "این جمله اول است. این جمله دوم است. این جمله سوم است.",
            "file_name": "sample.pdf",
            "page": 1
        }
    ]

    chunks = chunk_pages(pages)

    assert len(chunks) > 0
    assert all("text" in chunk for chunk in chunks)
    assert all(chunk["text"].strip() for chunk in chunks)


def test_chunk_metadata():
    pages = [
        {
            "text": "این یک متن آزمایشی است. این جمله دوم است.",
            "file_name": "document.pdf",
            "page": 3
        }
    ]

    chunks = chunk_pages(pages)

    assert all(chunk["file_name"] == "document.pdf" for chunk in chunks)
    assert all(chunk["page"] == 3 for chunk in chunks)


def test_empty_pages():
    pages = [
        {
            "text": "",
            "file_name": "empty.pdf",
            "page": 1
        }
    ]

    chunks = chunk_pages(pages)

    assert chunks == []


def test_chunk_text_preservation():
    text = "این جمله اول است. این جمله دوم است."

    pages = [
        {
            "text": text,
            "file_name": "sample.pdf",
            "page": 1
        }
    ]

    chunks = chunk_pages(pages)
    combined_text = " ".join(chunk["text"] for chunk in chunks)

    assert "این جمله اول است." in combined_text
    assert "این جمله دوم است." in combined_text
