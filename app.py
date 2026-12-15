
import os
import uuid
from pathlib import Path
from threading import RLock

from fastapi import FastAPI, Request, UploadFile, File, Header
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware
from pydantic import BaseModel
from werkzeug.utils import secure_filename

from rag.pdf_processing import extract_pdf_pages
from rag.chunking import chunk_pages
from rag.retrieval import retrieve_chunks
from rag.generation import generate_answer, NO_ANSWER_MESSAGE

MAX_FILE_SIZE = 25 * 1024 * 1024

app = FastAPI(title="DocMind Multi-RAG")

app.add_middleware(
    SessionMiddleware,
    secret_key=os.getenv("FLASK_SECRET_KEY", "change-this-secret-key")
)

BASE_DIR = Path(__file__).resolve().parent

app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static"
)

templates = Jinja2Templates(directory=BASE_DIR / "templates")

WORKSPACES = {}
WORKSPACES_LOCK = RLock()


class DeleteRequest(BaseModel):
    filename: str


class QuestionRequest(BaseModel):
    question: str


def get_workspace(request: Request):
    if "workspace_id" not in request.session:
        request.session["workspace_id"] = uuid.uuid4().hex

    workspace_id = request.session["workspace_id"]

    with WORKSPACES_LOCK:
        if workspace_id not in WORKSPACES:
            WORKSPACES[workspace_id] = {}

        return WORKSPACES[workspace_id]


def get_uploaded_files(request: Request):
    workspace = get_workspace(request)

    with WORKSPACES_LOCK:
        return [
            {
                "name": name,
                "size": len(file_data)
            }
            for name, file_data in workspace.items()
        ]


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


@app.get("/api/files")
def list_files(request: Request):
    return {"files": get_uploaded_files(request)}


@app.post("/api/upload")
async def upload_files(
    request: Request,
    files: list[UploadFile] = File(...)
):
    workspace = get_workspace(request)
    uploaded = []
    errors = []
    total_size = 0

    for file in files:
        if not file.filename:
            continue

        filename = secure_filename(file.filename)
        data = await file.read()
        await file.close()

        if not filename or Path(filename).suffix.lower() != ".pdf":
            errors.append(f"{file.filename}: فقط فایل PDF مجاز است.")
            continue

        if not data.startswith(b"%PDF"):
            errors.append(f"{filename}: فایل PDF معتبر نیست.")
            continue

        if len(data) > MAX_FILE_SIZE:
            errors.append(f"{filename}: حجم فایل بیشتر از ۲۵ مگابایت است.")
            continue

        if total_size + len(data) > MAX_FILE_SIZE:
            errors.append("حجم کل فایل‌های انتخاب‌شده بیشتر از ۲۵ مگابایت است.")
            continue

        total_size += len(data)

        original_name = Path(filename).stem
        extension = Path(filename).suffix
        counter = 1

        with WORKSPACES_LOCK:
            while filename in workspace:
                filename = f"{original_name}_{counter}{extension}"
                counter += 1

            workspace[filename] = data

        uploaded.append(filename)

    if not uploaded and not errors:
        return JSONResponse(
            {"error": "لطفاً حداقل یک فایل انتخاب کنید."},
            status_code=400
        )

    return {
        "uploaded": uploaded,
        "files": get_uploaded_files(request),
        "errors": errors
    }


@app.post("/api/delete")
def delete_file(data: DeleteRequest, request: Request):
    filename = data.filename
    safe_name = secure_filename(filename)

    if not safe_name or safe_name != filename:
        return JSONResponse(
            {"error": "نام فایل معتبر نیست."},
            status_code=400
        )

    if Path(safe_name).suffix.lower() != ".pdf":
        return JSONResponse(
            {"error": "فقط فایل PDF قابل حذف است."},
            status_code=400
        )

    workspace = get_workspace(request)

    with WORKSPACES_LOCK:
        if safe_name not in workspace:
            return JSONResponse(
                {"error": "فایل پیدا نشد."},
                status_code=404
            )

        del workspace[safe_name]

    return {"files": get_uploaded_files(request)}


@app.post("/api/ask")
def ask_question(
    data: QuestionRequest,
    request: Request,
    api_key: str = Header(default="", alias="X-Gemini-Api-Key")
):
    question = data.question.strip()
    api_key = api_key.strip()

    if not question:
        return JSONResponse(
            {"error": "لطفاً سؤال خود را وارد کنید."},
            status_code=400
        )

    if not api_key:
        return JSONResponse(
            {"error": "لطفاً Gemini API Key را وارد کنید."},
            status_code=400
        )

    workspace = get_workspace(request)

    with WORKSPACES_LOCK:
        pdf_files = [
            {
                "name": filename,
                "data": file_data
            }
            for filename, file_data in workspace.items()
        ]

    if not pdf_files:
        return JSONResponse(
            {"error": "ابتدا فایل PDF بارگذاری کنید."},
            status_code=400
        )

    stage = "استخراج متن PDF"

    try:
        pages = extract_pdf_pages(pdf_files)

        if not pages:
            return JSONResponse(
                {
                    "error": "متنی از فایل‌های PDF استخراج نشد. ممکن است فایل‌ها اسکن‌شده یا خالی باشند."
                },
                status_code=400
            )

        stage = "تقسیم متن به بخش‌های کوچک"
        chunks = chunk_pages(pages)

        if not chunks:
            return JSONResponse(
                {
                    "error": "متن استخراج شد، اما هیچ بخشی برای پردازش ایجاد نشد."
                },
                status_code=400
            )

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

        return {
            "answer": answer,
            "references": references
        }

    except Exception as e:
        app.logger.exception("Error during: %s", stage)

        return JSONResponse(
            {"error": f"خطا در مرحله «{stage}»: {str(e)}"},
            status_code=500
        )


@app.exception_handler(413)
async def file_too_large(request: Request, error):
    return JSONResponse(
        {"error": "حجم درخواست بیشتر از ۲۵ مگابایت است."},
        status_code=413
    )
