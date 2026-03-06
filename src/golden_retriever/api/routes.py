"""
FastAPI route handlers for the Golden Retriever API.
"""

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, HTTPException, UploadFile, File, Form
import aiofiles

from golden_retriever import __version__
from golden_retriever.retrieval import Retriever, create_retriever
from golden_retriever.generation import OpenAIProvider, RAGPromptBuilder
from golden_retriever.api.schemas import (
    HealthResponse,
    IngestTextRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SearchRequest,
    SearchResponse,
    ContextItem,
    DocumentsResponse,
    StatsResponse,
    DeleteResponse,
)


router = APIRouter()

# Global retriever and LLM instances (initialized lazily)
_retriever: Retriever | None = None
_llm: OpenAIProvider | None = None
_prompt_builder: RAGPromptBuilder | None = None


def get_retriever() -> Retriever:
    """Get or create the global retriever instance."""
    global _retriever
    if _retriever is None:
        _retriever = create_retriever()
    return _retriever


def get_llm() -> OpenAIProvider:
    """Get or create the global LLM instance."""
    global _llm
    if _llm is None:
        _llm = OpenAIProvider()
    return _llm


def get_prompt_builder() -> RAGPromptBuilder:
    """Get or create the global prompt builder."""
    global _prompt_builder
    if _prompt_builder is None:
        _prompt_builder = RAGPromptBuilder()
    return _prompt_builder


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Check if the API is running."""
    return HealthResponse(status="healthy", version=__version__)


@router.post("/ingest/text", response_model=IngestResponse)
async def ingest_text(request: IngestTextRequest):
    """Ingest raw text into the knowledge base."""
    retriever = get_retriever()

    try:
        chunks_added = retriever.ingest_text(
            text=request.text,
            source=request.source,
            metadata=request.metadata,
        )
        return IngestResponse(
            success=True,
            chunks_added=chunks_added,
            message=f"Successfully ingested {chunks_added} chunks",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ingest/file", response_model=IngestResponse)
async def ingest_file(
    file: Annotated[UploadFile, File(description="File to ingest")],
):
    """Upload and ingest a file into the knowledge base."""
    retriever = get_retriever()

    # Save uploaded file temporarily
    temp_dir = Path("./temp_uploads")
    temp_dir.mkdir(exist_ok=True)
    temp_path = temp_dir / file.filename

    try:
        async with aiofiles.open(temp_path, "wb") as f:
            content = await file.read()
            await f.write(content)

        chunks_added = retriever.ingest_file(temp_path)

        return IngestResponse(
            success=True,
            chunks_added=chunks_added,
            message=f"Successfully ingested {file.filename} ({chunks_added} chunks)",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if temp_path.exists():
            temp_path.unlink()


@router.post("/ingest/directory", response_model=IngestResponse)
async def ingest_directory(
    directory_path: Annotated[str, Form(description="Path to directory")],
    glob_pattern: Annotated[str, Form(description="Glob pattern")] = "**/*",
):
    """Ingest all supported files from a directory."""
    retriever = get_retriever()

    path = Path(directory_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Directory not found: {directory_path}")
    if not path.is_dir():
        raise HTTPException(status_code=400, detail=f"Path is not a directory: {directory_path}")

    try:
        chunks_added = retriever.ingest_directory(path, glob_pattern=glob_pattern)
        return IngestResponse(
            success=True,
            chunks_added=chunks_added,
            message=f"Successfully ingested directory ({chunks_added} chunks)",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Query the knowledge base and get an AI-generated answer."""
    retriever = get_retriever()
    llm = get_llm()
    prompt_builder = get_prompt_builder()

    try:
        retrieval_result = retriever.retrieve(
            query=request.question,
            top_k=request.top_k,
        )

        if not retrieval_result.results:
            return QueryResponse(
                answer="I couldn't find any relevant information in the knowledge base to answer your question.",
                question=request.question,
                sources=[],
                context=None,
                model=llm.model_name,
                usage={},
            )

        system_prompt, user_prompt = prompt_builder.build_prompt(
            question=request.question,
            retrieval_result=retrieval_result,
        )

        generation_result = await llm.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=0.7,
        )

        context_items = None
        if request.include_context:
            context_items = [
                ContextItem(
                    content=r.content,
                    source=r.source,
                    score=r.score,
                    metadata=r.metadata,
                )
                for r in retrieval_result.results
            ]

        return QueryResponse(
            answer=generation_result.answer,
            question=request.question,
            sources=retrieval_result.sources,
            context=context_items,
            model=generation_result.model,
            usage=generation_result.usage,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """Perform semantic search without LLM generation."""
    retriever = get_retriever()

    try:
        retrieval_result = retriever.retrieve(
            query=request.query,
            top_k=request.top_k,
        )

        results = [
            ContextItem(
                content=r.content,
                source=r.source,
                score=r.score,
                metadata=r.metadata,
            )
            for r in retrieval_result.results
        ]

        return SearchResponse(query=request.query, results=results)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/documents", response_model=DocumentsResponse)
async def list_documents():
    """List all document sources in the knowledge base."""
    retriever = get_retriever()

    try:
        stats = retriever.get_stats()
        return DocumentsResponse(
            sources=stats.get("sources", []),
            total_chunks=stats.get("count", 0),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stats", response_model=StatsResponse)
async def get_stats():
    """Get statistics about the knowledge base."""
    retriever = get_retriever()

    try:
        stats = retriever.get_stats()
        return StatsResponse(
            collection_name=stats.get("collection_name", "unknown"),
            total_chunks=stats.get("count", 0),
            sources=stats.get("sources", []),
            persist_directory=stats.get("persist_directory", "unknown"),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/documents/{source:path}", response_model=DeleteResponse)
async def delete_document(source: str):
    """Delete all chunks from a specific source."""
    retriever = get_retriever()

    try:
        deleted_count = retriever.delete_source(source)
        return DeleteResponse(
            success=True,
            deleted_count=deleted_count,
            message=f"Deleted {deleted_count} chunks from {source}",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/documents", response_model=DeleteResponse)
async def clear_all():
    """Delete all documents from the knowledge base."""
    retriever = get_retriever()

    try:
        stats = retriever.get_stats()
        count = stats.get("count", 0)
        retriever.clear()
        return DeleteResponse(
            success=True,
            deleted_count=count,
            message="Cleared all documents from the knowledge base",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
