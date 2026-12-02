"""REST API for the same pipeline the Streamlit app uses.

    export GEMINI_API_KEY=...
    uvicorn api:app --reload        # docs at http://localhost:8000/docs
"""
from collections import OrderedDict
import os
from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

import providers
from rag import MAX_BYTES, PDFError, PDFIndex, answer_question, read_pdf, split_pages

MAX_DOCUMENTS = 20  # Indexes live in memory; the oldest is dropped when this is exceeded.

app = FastAPI(title="PageCite API", description="Ask questions about a PDF and get answers with page citations.")
documents: OrderedDict[str, PDFIndex] = OrderedDict()
documents_lock = Lock()  # FastAPI runs these endpoints in a thread pool.


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    pages: int
    passages: int
    skipped_pages: list[int]


class AskRequest(BaseModel):
    document_id: str
    question: str = Field(min_length=1, max_length=2000)


class Source(BaseModel):
    page: int
    quote: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


def api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise HTTPException(503, "The server has no GEMINI_API_KEY configured.")
    return key


def gemini_failed(exc: Exception) -> HTTPException:
    # 502: the request was fine, but the upstream Gemini call failed (quota, outage...).
    return HTTPException(502, providers.error_message(exc))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
def upload(file: UploadFile = File(...)):
    """Read a PDF, split it into page-tagged passages and build its search index."""
    key = api_key()
    data = file.file.read(MAX_BYTES + 1)  # One byte over the limit is enough for read_pdf to reject it.
    filename = file.filename or "upload.pdf"
    try:
        parsed = read_pdf(data, filename)
        chunks = split_pages(parsed.pages)
    except PDFError as exc:
        raise HTTPException(400, str(exc)) from exc
    embeddings = providers.GeminiEmbeddings(key)
    try:
        index = PDFIndex.build(chunks, embeddings)
    except Exception as exc:
        raise gemini_failed(exc) from exc
    finally:
        embeddings.close()
    document_id = uuid4().hex
    with documents_lock:
        documents[document_id] = index
        while len(documents) > MAX_DOCUMENTS:
            documents.popitem(last=False)
    return UploadResponse(document_id=document_id, filename=filename, pages=parsed.total_pages,
                          passages=len(chunks), skipped_pages=parsed.skipped_pages)


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """Answer a question about an uploaded PDF, citing the pages and quotes it used."""
    key = api_key()
    if not request.question.strip():
        raise HTTPException(400, "Enter a question first.")
    with documents_lock:
        index = documents.get(request.document_id)
    if index is None:
        raise HTTPException(404, "Unknown document_id. Upload the PDF again; documents are kept in memory only.")
    embeddings = providers.GeminiEmbeddings(key)
    try:
        answer = answer_question(request.question, index, embeddings, providers.make_model(key))
    except Exception as exc:
        raise gemini_failed(exc) from exc
    finally:
        embeddings.close()
    return AskResponse(answer=answer.text,
                       sources=[Source(page=s["page"], quote=s["quote"]) for s in answer.sources])
