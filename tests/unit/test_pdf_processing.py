
import fitz

from rag.pdf_processing import extract_pdf_pages


def create_pdf():
    document = fitz.open()

    page1 = document.new_page()
    page1.insert_text((50, 50), "This is the first page.")

    page2 = document.new_page()
    page2.insert_text((50, 50), "This is the second page.")

    pdf_data = document.tobytes()
    document.close()

    return pdf_data


def test_extract_pdf_pages():
    pdf_files = [
        {
            "name": "sample.pdf",
            "data": create_pdf()
        }
    ]

    pages = extract_pdf_pages(pdf_files)

    assert len(pages) == 2
    assert pages[0]["text"].strip() == "This is the first page."
    assert pages[1]["text"].strip() == "This is the second page."


def test_page_numbers():
    pdf_files = [
        {
            "name": "sample.pdf",
            "data": create_pdf()
        }
    ]

    pages = extract_pdf_pages(pdf_files)

    assert pages[0]["page"] == 1
    assert pages[1]["page"] == 2


def test_file_name_preservation():
    pdf_files = [
        {
            "name": "document.pdf",
            "data": create_pdf()
        }
    ]

    pages = extract_pdf_pages(pdf_files)

    assert all(page["file_name"] == "document.pdf" for page in pages)


def test_empty_pdf():
    document = fitz.open()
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

    assert pages == []
