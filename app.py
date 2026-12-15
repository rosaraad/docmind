
import os
import uuid
from pathlib import Path
from threading import RLock

from flask import Flask, jsonify, request, session, render_template
from werkzeug.utils import secure_filename

from rag.pdf_processing import extract_pdf_pages
from rag.chunking import chunk_pages
from rag.retrieval import retrieve_chunks
from rag.generation import generate_answer, NO_ANSWER_MESSAGE

MAX_FILE_SIZE = 25 * 1024 * 1024

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "change-this-secret-key")
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

WORKSPACES = {}
WORKSPACES_LOCK = RLock()


def get_workspace():
    if "workspace_id" not in session:
        session["workspace_id"] = uuid.uuid4().hex

    workspace_id = session["workspace_id"]

    with WORKSPACES_LOCK:
        if workspace_id not in WORKSPACES:
            WORKSPACES[workspace_id] = {}

        return WORKSPACES[workspace_id]


def get_uploaded_files():
    workspace = get_workspace()

    return [
        {
            "name": name,
            "size": len(file_data)
        }
        for name, file_data in workspace.items()
    ]


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/files")
def list_files():
    return jsonify(files=get_uploaded_files())


@app.post("/api/upload")
def upload_files():
    workspace = get_workspace()
    uploaded = []
    errors = []

    for file in request.files.getlist("files"):
        if not file.filename:
            continue

        filename = secure_filename(file.filename)
        data = file.read()

        if not filename or Path(filename).suffix.lower() != ".pdf":
            errors.append(f"{file.filename}: فقط فایل PDF مجاز است.")
            continue

        if not data.startswith(b"%PDF"):
            errors.append(f"{filename}: فایل PDF معتبر نیست.")
            continue

        if len(data) > MAX_FILE_SIZE:
            errors.append(f"{filename}: حجم فایل بیشتر از ۲۵ مگابایت است.")
            continue

        original_name = Path(filename).stem
        extension = Path(filename).suffix
        counter = 1

        while filename in workspace:
            filename = f"{original_name}_{counter}{extension}"
            counter += 1

        workspace[filename] = data
        uploaded.append(filename)

    if not uploaded and not errors:
        return jsonify(error="لطفاً حداقل یک فایل انتخاب کنید."), 400

    return jsonify(
        uploaded=uploaded,
        files=get_uploaded_files(),
        errors=errors
    )


@app.post("/api/delete")
def delete_file():
    filename = (request.get_json(silent=True) or {}).get("filename", "")
    safe_name = secure_filename(filename)

    if not safe_name or safe_name != filename:
        return jsonify(error="نام فایل معتبر نیست."), 400

    if Path(safe_name).suffix.lower() != ".pdf":
        return jsonify(error="فقط فایل PDF قابل حذف است."), 400

    workspace = get_workspace()

    if safe_name not in workspace:
        return jsonify(error="فایل پیدا نشد."), 404

    del workspace[safe_name]

    return jsonify(files=get_uploaded_files())


@app.post("/api/ask")
def ask_question():
    data = request.get_json(silent=True) or {}

    question = (data.get("question") or "").strip()
    api_key = request.headers.get("X-Gemini-Api-Key", "").strip()

    if not question:
        return jsonify(error="لطفاً سؤال خود را وارد کنید."), 400

    if not api_key:
        return jsonify(error="لطفاً Gemini API Key را وارد کنید."), 400

    workspace = get_workspace()

    if not workspace:
        return jsonify(error="ابتدا فایل PDF بارگذاری کنید."), 400

    pdf_files = [
        {
            "name": filename,
            "data": file_data
        }
        for filename, file_data in workspace.items()
    ]

    stage = "استخراج متن PDF"

    try:
        pages = extract_pdf_pages(pdf_files)

        if not pages:
            return jsonify(
                error="متنی از فایل‌های PDF استخراج نشد. ممکن است فایل‌ها اسکن‌شده یا خالی باشند."
            ), 400

        stage = "تقسیم متن به بخش‌های کوچک"
        chunks = chunk_pages(pages)

        if not chunks:
            return jsonify(
                error="متن استخراج شد، اما هیچ بخشی برای پردازش ایجاد نشد."
            ), 400

        stage = "بازیابی اطلاعات و ساخت Embedding"
        references = retrieve_chunks(
            question=question,
            chunks=chunks,
            api_key=api_key,
            top_k=3
        )

        stage = "تولید پاسخ با Gemini"
        answer = generate_answer(
            question=question,
            references=references,
            api_key=api_key
        )

        if answer.strip() == NO_ANSWER_MESSAGE:
            references = []

        return jsonify(
            answer=answer,
            references=references
        )

    except Exception as e:
        app.logger.exception("Error during: %s", stage)

        return jsonify(
            error=f"خطا در مرحله «{stage}»: {str(e)}"
        ), 500


@app.errorhandler(413)
def file_too_large(error):
    return jsonify(error="حجم درخواست بیشتر از ۲۵ مگابایت است."), 413


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
