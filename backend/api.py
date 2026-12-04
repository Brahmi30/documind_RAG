
"""
DocuMind FastAPI REST API server.

Run locally:
    uvicorn api:app --reload --host 0.0.0.0 --port 8000
    http://localhost:8000/docs
"""

from pathlib import Path
from typing import List, Optional, Union

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src import config
from src.ask import answer, answer_with_trace
from src.ingest import delete_document, get_collection, ingest_file, list_documents


app = FastAPI(
    title="DocuMind RAG API",
    description="General-purpose multi-format Retrieval-Augmented Generation API powered by ChromaDB, BM25, and Groq.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CitationItem(BaseModel):
    index: int
    source: str
    page: int
    location: str
    snippet: str
    distance: float


class AskRequest(BaseModel):
    question: str = Field(
        ..., min_length=1,
        description="User question to answer from indexed documents."
    )
    source_filter: Optional[Union[str, List[str]]] = None
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    rewrite: Optional[bool] = None
    hybrid: Optional[bool] = None


class AskResponse(BaseModel):
    question: str
    answer: str
    answerable: bool
    citations: List[CitationItem]


class UploadFileResult(BaseModel):
    filename: str
    chunks: int
    status: str
    detail: Optional[str] = None


class UploadResponse(BaseModel):
    uploaded: List[UploadFileResult]
    total_chunks_added: int
    collection_total_chunks: int


class DocumentInfo(BaseModel):
    source: str
    chunks: int
    file_type: str
    on_disk: bool
    size_bytes: Optional[int] = None


class DocumentsListResponse(BaseModel):
    documents: List[DocumentInfo]
    total_documents: int
    total_chunks: int


@app.get("/health", tags=["System"])
def health_check():
    """Return service health and active RAG configuration."""
    return {
        "status": "ok",
        "model": config.GROQ_MODEL,
        "embed_model": config.EMBED_MODEL,
        "hybrid_default": config.DEFAULT_HYBRID,
        "supported_extensions": list(config.SUPPORTED_EXTENSIONS),
    }


@app.post("/upload", response_model=UploadResponse, tags=["Documents"])
def upload_documents(files: List[UploadFile] = File(...)):
    """Upload documents and index them."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    data_dir = Path(config.DATA_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)

    results: List[UploadFileResult] = []
    total_added = 0

    for upload in files:
        filename = Path(upload.filename or "").name

        if not filename:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is missing a valid filename."
            )

        ext = Path(filename).suffix.lower()

        if ext not in config.SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file format '{ext}' for '{filename}'. "
                       f"Allowed: {', '.join(config.SUPPORTED_EXTENSIONS)}",
            )

        dest = data_dir / filename

        try:
            content = upload.file.read()

            if not content:
                results.append(
                    UploadFileResult(
                        filename=filename,
                        chunks=0,
                        status="skipped",
                        detail="Uploaded file is empty.",
                    )
                )
                continue

            dest.write_bytes(content)

            chunks_count = ingest_file(
                dest,
                collection_name=config.DEFAULT_COLLECTION
            )

            if chunks_count == 0:
                results.append(
                    UploadFileResult(
                        filename=filename,
                        chunks=0,
                        status="warning",
                        detail="No extractable text found in document.",
                    )
                )
            else:
                total_added += chunks_count
                results.append(
                    UploadFileResult(
                        filename=filename,
                        chunks=chunks_count,
                        status="indexed",
                    )
                )

        except Exception as exc:
            results.append(
                UploadFileResult(
                    filename=filename,
                    chunks=0,
                    status="error",
                    detail=str(exc),
                )
            )

    col_count = get_collection(config.DEFAULT_COLLECTION).count()

    return UploadResponse(
        uploaded=results,
        total_chunks_added=total_added,
        collection_total_chunks=col_count,
    )


@app.get("/documents", response_model=DocumentsListResponse, tags=["Documents"])
def get_documents():
    """List ingested documents and their chunk counts."""
    docs = list_documents(
        collection_name=config.DEFAULT_COLLECTION,
        data_dir=config.DATA_DIR,
    )

    return DocumentsListResponse(
        documents=[DocumentInfo(**d) for d in docs],
        total_documents=len(docs),
        total_chunks=sum(d["chunks"] for d in docs),
    )


@app.delete("/documents/{doc_name}", tags=["Documents"])
def remove_document(doc_name: str):
    """Remove an ingested document from ChromaDB and disk."""
    safe_name = Path(doc_name).name

    res = delete_document(
        safe_name,
        collection_name=config.DEFAULT_COLLECTION,
        data_dir=config.DATA_DIR,
    )

    if not res["existed"]:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{safe_name}' not found."
        )

    return res


@app.post("/ask", response_model=AskResponse, tags=["Q&A"])
def ask_question(payload: AskRequest):
    """Normal DocuMind question-answering endpoint."""
    question = payload.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:
        out = answer(
            question=question,
            collection=config.DEFAULT_COLLECTION,
            rewrite=payload.rewrite,
            hybrid=payload.hybrid,
            source_filter=payload.source_filter,
            top_k=payload.top_k or config.TOP_K,
        )

    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"RAG pipeline error: {exc}"
        ) from exc

    return AskResponse(
        question=question,
        answer=out["answer"],
        answerable=out["answerable"],
        citations=[CitationItem(**c) for c in out["citations"]],
    )


@app.post("/ask/trace", tags=["RAG Lab"])
def ask_question_with_trace(payload: AskRequest):
    """
    Answer a question and return the actual intermediate RAG execution trace.
    """
    question = payload.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:
        out = answer_with_trace(
            question=question,
            collection=config.DEFAULT_COLLECTION,
            rewrite=payload.rewrite,
            hybrid=payload.hybrid,
            source_filter=payload.source_filter,
            top_k=payload.top_k or config.TOP_K,
        )

        return {
            "question": question,
            "result": out["result"],
            "trace": out["trace"],
        }

    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"RAG trace pipeline error: {exc}"
        ) from exc
