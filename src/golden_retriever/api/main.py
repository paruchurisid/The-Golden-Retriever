"""
FastAPI application entry point.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from golden_retriever import __version__
from golden_retriever.config import settings
from golden_retriever.api.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup and shutdown."""
    # Startup: any initialization can go here
    print(f"Golden Retriever v{__version__} starting...")
    print(f"Vector store directory: {settings.get_chroma_path()}")
    yield
    # Shutdown: cleanup can go here
    print("Shutting down...")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Golden Retriever",
        description="A RAG system for document retrieval and AI-powered question answering",
        version=__version__,
        lifespan=lifespan,
    )

    # Configure CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include API routes
    app.include_router(router, prefix="/api/v1", tags=["RAG"])

    @app.get("/")
    async def root():
        """Root endpoint with API info."""
        return {
            "name": "Golden Retriever",
            "version": __version__,
            "description": "RAG system for document retrieval and AI-powered Q&A",
            "docs": "/docs",
            "api": "/api/v1",
        }

    return app


# Create the default app instance
app = create_app()


def run_server(host: str | None = None, port: int | None = None):
    """Run the API server."""
    import uvicorn

    uvicorn.run(
        "golden_retriever.api.main:app",
        host=host or settings.api_host,
        port=port or settings.api_port,
        reload=True,
    )


if __name__ == "__main__":
    run_server()
