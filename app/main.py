"""FastAPI application entrypoint for CampusIQ."""

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import settings
from app.ingestion import DocumentNotFoundError, IngestionError, load_chunks_file
from app.ollama_client import (
    OllamaClient,
    OllamaClientError,
    OllamaConnectionError,
    OllamaResponseError,
    OllamaTimeoutError,
)
from app.rag import answer_question
from app.retrieval import (
    CorruptedIndexError,
    IndexNotFoundError,
    InvalidQueryError,
    get_retriever,
)

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Fully local university document question-answering assistant.",
)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

ollama_client = OllamaClient()


@app.get("/", include_in_schema=False)
def read_homepage() -> FileResponse:
    """Serve the CampusIQ web interface."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path, media_type="text/html")


@app.get("/document/pdf", include_in_schema=False)
def get_curriculum_pdf() -> FileResponse:
    """Serve only the configured curriculum PDF inline (fixed safe route)."""
    pdf_path = Path(settings.pdf_path)
    if not pdf_path.is_file():
        raise HTTPException(status_code=404, detail="Curriculum PDF file not found.")
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename=pdf_path.name,
        content_disposition_type="inline",
    )


class HealthResponse(BaseModel):
    """Structured response returned by GET /health."""

    status: str
    service: str
    version: str
    ollama_url: str
    ollama_reachable: bool
    required_model: str
    model_installed: bool
    installed_models: list[str]
    error: str | None = None


class DocumentResponse(BaseModel):
    """Structured response returned by GET /document."""

    status: str
    source: str | None = None
    page_count: int = 0
    chunk_count: int = 0
    metadata: dict[str, Any] | None = None
    error: str | None = None


class SearchRequest(BaseModel):
    """Validated request body for POST /search."""

    question: str = Field(..., min_length=1, description="Question to search for.")
    top_k: int = Field(
        default=settings.default_top_k,
        ge=1,
        le=settings.max_top_k,
        description="Maximum number of relevant chunks to return.",
    )


class SearchResultItem(BaseModel):
    """Single retrieved chunk returned by POST /search."""

    chunk_id: str
    source: str
    page_number: int
    text: str
    score: float


class SearchResponse(BaseModel):
    """Structured response returned by POST /search."""

    question: str
    top_k: int
    total_results: int
    results: list[SearchResultItem]


class AskRequest(BaseModel):
    """Validated request body for POST /ask."""

    question: str = Field(..., min_length=1, description="Question to answer from the document.")


class CitationItem(BaseModel):
    """Validated citation metadata for a supporting chunk."""

    chunk_id: str
    source: str
    page_number: int
    score: float


class AskResponse(BaseModel):
    """Structured response returned by POST /ask."""

    question: str
    answer: str
    status: str
    citations: list[CitationItem]
    supporting_passages: list[str]
    page_numbers: list[int]
    model: str
    response_time_ms: float


@app.get("/health", response_model=HealthResponse, tags=["health"])
def get_health() -> HealthResponse:
    """Check whether local Ollama is reachable and the required model is installed."""
    health = ollama_client.check_health(required_model=settings.ollama_model)

    if health.reachable and health.model_installed:
        status = "ok"
    elif health.reachable:
        status = "degraded"
    else:
        status = "unavailable"

    return HealthResponse(
        status=status,
        service=settings.app_name,
        version=settings.app_version,
        ollama_url=ollama_client.base_url,
        ollama_reachable=health.reachable,
        required_model=settings.ollama_model,
        model_installed=health.model_installed,
        installed_models=health.installed_models,
        error=health.error,
    )


@app.get("/document", response_model=DocumentResponse, tags=["document"])
def get_document() -> DocumentResponse:
    """Return metadata, page count, and chunk count for the ingested PDF document."""
    try:
        data = load_chunks_file(settings.chunks_path)
    except DocumentNotFoundError as exc:
        return DocumentResponse(
            status="not_ingested",
            error=str(exc),
        )
    except IngestionError as exc:
        return DocumentResponse(
            status="error",
            error=str(exc),
        )

    metadata = data.get("metadata", {})
    chunks = data.get("chunks", [])
    page_count = int(metadata.get("page_count", 0))
    chunk_count = int(metadata.get("chunk_count", len(chunks)))
    source = metadata.get("source")

    return DocumentResponse(
        status="ready",
        source=source,
        page_count=page_count,
        chunk_count=chunk_count,
        metadata=metadata,
        error=None,
    )


@app.post("/search", response_model=SearchResponse, tags=["retrieval"])
def search_document(request: SearchRequest) -> SearchResponse:
    """Search indexed document chunks using BM25 and return top-k relevant passages."""
    try:
        retriever = get_retriever(settings.chunks_path)
        results = retriever.search(question=request.question, top_k=request.top_k)
    except InvalidQueryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except IndexNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except CorruptedIndexError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return SearchResponse(
        question=request.question.strip(),
        top_k=request.top_k,
        total_results=len(results),
        results=[
            SearchResultItem(
                chunk_id=hit.chunk_id,
                source=hit.source,
                page_number=hit.page_number,
                text=hit.text,
                score=hit.score,
            )
            for hit in results
        ],
    )


@app.post("/ask", response_model=AskResponse, tags=["rag"])
def ask_question(request: AskRequest) -> AskResponse:
    """Answer a question strictly from top-3 BM25 retrieved passages using local Ollama."""
    try:
        rag_result = answer_question(
            question=request.question,
            ollama_client=ollama_client,
            chunks_path=settings.chunks_path,
            top_k=settings.default_top_k,
        )
    except InvalidQueryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except IndexNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except CorruptedIndexError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except OllamaTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except OllamaConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (OllamaResponseError, OllamaClientError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return AskResponse(
        question=rag_result.question,
        answer=rag_result.answer,
        status=rag_result.status,
        citations=[
            CitationItem(
                chunk_id=c.chunk_id,
                source=c.source,
                page_number=c.page_number,
                score=c.score,
            )
            for c in rag_result.citations
        ],
        supporting_passages=rag_result.supporting_passages,
        page_numbers=rag_result.page_numbers,
        model=rag_result.model,
        response_time_ms=rag_result.response_time_ms,
    )
