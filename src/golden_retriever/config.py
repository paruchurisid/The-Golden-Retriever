"""
Configuration management using Pydantic Settings.
Loads configuration from environment variables and .env files.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # OpenAI Configuration
    openai_api_key: str = Field(default="", description="OpenAI API key for LLM calls")

    # LLM Configuration
    llm_provider: Literal["openai"] = Field(
        default="openai", description="LLM provider to use"
    )
    llm_model: str = Field(
        default="gpt-4o-mini", description="Model name for the LLM provider"
    )

    # Embedding Configuration
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="Sentence transformer model for embeddings",
    )

    # Chunking Configuration
    chunk_size: int = Field(
        default=500, ge=100, le=2000, description="Maximum tokens per chunk"
    )
    chunk_overlap: int = Field(
        default=50, ge=0, le=500, description="Overlap between chunks in tokens"
    )

    # Retrieval Configuration
    top_k: int = Field(
        default=5, ge=1, le=20, description="Number of documents to retrieve"
    )

    # Vector Store Configuration
    chroma_persist_dir: Path = Field(
        default=Path("./chroma_db"), description="Directory to persist ChromaDB data"
    )
    collection_name: str = Field(
        default="golden_retriever", description="Name of the ChromaDB collection"
    )

    # API Configuration
    api_host: str = Field(default="0.0.0.0", description="API server host")
    api_port: int = Field(default=8000, ge=1, le=65535, description="API server port")

    def get_chroma_path(self) -> Path:
        """Get the absolute path to the ChromaDB directory."""
        return self.chroma_persist_dir.resolve()


settings = Settings()
