
import fitz


def extract_pdf_pages(pdf_files):
    pages = []

    for pdf_file in pdf_files:
        with fitz.open(
            stream=pdf_file["data"],
            filetype="pdf"
        ) as document:

            for page_number, page in enumerate(document, start=1):
                text = page.get_text("text", sort=False)

                text = text.replace("\u200e", "")
                text = text.replace("\u200f", "")
                text = text.replace("\ufeff", "")
                text = text.replace("\u064a", "\u06cc")
                text = text.replace("\u0643", "\u06a9")

                text = "\n".join(
                    line.strip()
                    for line in text.splitlines()
                    if line.strip()
                )

                if text.strip():
                    pages.append({
                        "text": text,
                        "file_name": pdf_file["name"],
                        "page": page_number
                    })

    return pages
