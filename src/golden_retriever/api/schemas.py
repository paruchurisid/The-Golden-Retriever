"""
Pydantic schemas for API request/response models.
"""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "healthy"
    version: str


class IngestTextRequest(BaseModel):
    """Request to ingest raw text."""

    text: str = Field(..., min_length=1, description="Text content to ingest")
    source: str = Field(default="manual_input", description="Source identifier")
    metadata: dict | None = Field(default=None, description="Optional metadata")


class IngestResponse(BaseModel):
    """Response after ingesting documents."""

    success: bool
    chunks_added: int
    message: str


class QueryRequest(BaseModel):
    """Request to query the knowledge base."""

    question: str = Field(..., min_length=1, description="The question to answer")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of results to retrieve")
    include_context: bool = Field(default=True, description="Include retrieved context in response")


class ContextItem(BaseModel):
    """A single context item from retrieval."""

    content: str
    source: str
    score: float
    metadata: dict


class QueryResponse(BaseModel):
    """Response from querying the knowledge base."""

    answer: str
    question: str
    sources: list[str]
    context: list[ContextItem] | None = None
    model: str
    usage: dict


class SearchRequest(BaseModel):
    """Request for semantic search without generation."""

    query: str = Field(..., min_length=1, description="Search query")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of results")


class SearchResponse(BaseModel):
    """Response from semantic search."""

    query: str
    results: list[ContextItem]


class DocumentInfo(BaseModel):
    """Information about an indexed document source."""

    source: str
    chunk_count: int


class DocumentsResponse(BaseModel):
    """Response listing all documents."""

    sources: list[str]
    total_chunks: int


class StatsResponse(BaseModel):
    """Response with knowledge base statistics."""

    collection_name: str
    total_chunks: int
    sources: list[str]
    persist_directory: str


class DeleteResponse(BaseModel):
    """Response after deleting documents."""

    success: bool
    deleted_count: int
    message: str
