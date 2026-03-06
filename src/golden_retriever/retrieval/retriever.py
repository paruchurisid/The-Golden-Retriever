"""
Retriever module combining document ingestion, embedding, and vector search.
Provides a high-level interface for the RAG pipeline.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from golden_retriever.config import settings
from golden_retriever.ingestion import (
    Document,
    Chunk,
    Chunker,
    load_document,
)
from golden_retriever.embeddings import EmbeddingModel, get_default_embeddings
from golden_retriever.vectorstore import ChromaStore, SearchResult


@dataclass
class RetrievalResult:
    """Represents the result of a retrieval query."""

    query: str
    results: list[SearchResult] = field(default_factory=list)

    @property
    def contexts(self) -> list[str]:
        """Get just the text content from results."""
        return [r.content for r in self.results]

    @property
    def sources(self) -> list[str]:
        """Get unique source documents."""
        seen = set()
        sources = []
        for r in self.results:
            if r.source not in seen:
                seen.add(r.source)
                sources.append(r.source)
        return sources

    def format_context(self, max_length: int | None = None) -> str:
        """
        Format the retrieval results as context for LLM prompts.
        
        Args:
            max_length: Optional maximum character length for the formatted context.
            
        Returns:
            Formatted string with numbered context passages.
        """
        if not self.results:
            return "No relevant context found."

        parts = []
        for i, result in enumerate(self.results, 1):
            source = Path(result.source).name if result.source != "unknown" else "Unknown"
            score = f"{result.score:.3f}" if result.score > 0 else "N/A"
            part = f"[{i}] (Source: {source}, Score: {score})\n{result.content}"
            parts.append(part)

        formatted = "\n\n".join(parts)

        if max_length and len(formatted) > max_length:
            formatted = formatted[:max_length] + "..."

        return formatted


class Retriever:
    """
    High-level retriever combining document processing and vector search.
    Handles the full pipeline from document ingestion to semantic retrieval.
    """

    def __init__(
        self,
        vector_store: ChromaStore | None = None,
        embedding_model: EmbeddingModel | None = None,
        chunker: Chunker | None = None,
    ):
        """
        Initialize the retriever.
        
        Args:
            vector_store: Vector store for embeddings. Creates default if None.
            embedding_model: Embedding model to use. Uses default if None.
            chunker: Text chunker for documents. Creates default if None.
        """
        self._embedding_model = embedding_model
        self._chunker = chunker
        self._vector_store = vector_store

    def _get_embedding_model(self) -> EmbeddingModel:
        """Get or create the embedding model."""
        if self._embedding_model is None:
            self._embedding_model = get_default_embeddings()
        return self._embedding_model

    def _get_chunker(self) -> Chunker:
        """Get or create the chunker."""
        if self._chunker is None:
            self._chunker = Chunker()
        return self._chunker

    def _get_vector_store(self) -> ChromaStore:
        """Get or create the vector store."""
        if self._vector_store is None:
            self._vector_store = ChromaStore(
                embedding_model=self._get_embedding_model()
            )
        return self._vector_store

    def ingest_file(self, file_path: str | Path) -> int:
        """
        Ingest a single file into the knowledge base.
        
        Args:
            file_path: Path to the file to ingest.
            
        Returns:
            Number of chunks added.
        """
        documents = load_document(file_path)
        return self.ingest_documents(documents)

    def ingest_directory(self, directory_path: str | Path, glob_pattern: str = "**/*") -> int:
        """
        Ingest all supported files from a directory.
        
        Args:
            directory_path: Path to the directory.
            glob_pattern: Glob pattern for file matching.
            
        Returns:
            Number of chunks added.
        """
        from golden_retriever.ingestion import DirectoryLoader

        loader = DirectoryLoader(directory_path, glob_pattern=glob_pattern)
        documents = loader.load()
        return self.ingest_documents(documents)

    def ingest_documents(self, documents: Sequence[Document]) -> int:
        """
        Ingest pre-loaded documents into the knowledge base.
        
        Args:
            documents: Sequence of Document objects to ingest.
            
        Returns:
            Number of chunks added.
        """
        if not documents:
            return 0

        chunker = self._get_chunker()
        chunks = chunker.chunk_documents(documents)

        if not chunks:
            return 0

        vector_store = self._get_vector_store()
        vector_store.add_chunks(chunks)

        return len(chunks)

    def ingest_text(
        self,
        text: str,
        source: str = "manual_input",
        metadata: dict | None = None,
    ) -> int:
        """
        Ingest raw text into the knowledge base.
        
        Args:
            text: The text content to ingest.
            source: Source identifier for the text.
            metadata: Optional additional metadata.
            
        Returns:
            Number of chunks added.
        """
        base_metadata = {"source": source}
        if metadata:
            base_metadata.update(metadata)

        doc = Document(content=text, metadata=base_metadata)
        return self.ingest_documents([doc])

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        filter_metadata: dict | None = None,
    ) -> RetrievalResult:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: The search query.
            top_k: Number of results to return. Defaults to settings.top_k.
            filter_metadata: Optional metadata filter for the search.
            
        Returns:
            RetrievalResult containing the query and matching documents.
        """
        top_k = top_k or settings.top_k
        vector_store = self._get_vector_store()

        results = vector_store.search(
            query=query,
            top_k=top_k,
            filter_metadata=filter_metadata,
        )

        return RetrievalResult(query=query, results=results)

    def delete_source(self, source: str) -> int:
        """
        Delete all documents from a specific source.
        
        Args:
            source: The source path to delete.
            
        Returns:
            Number of documents deleted.
        """
        vector_store = self._get_vector_store()
        return vector_store.delete_by_source(source)

    def clear(self) -> None:
        """Clear all documents from the knowledge base."""
        vector_store = self._get_vector_store()
        vector_store.delete_collection()
        # Reset to get fresh collection
        self._vector_store = None

    def get_stats(self) -> dict:
        """
        Get statistics about the knowledge base.
        
        Returns:
            Dictionary with statistics including document count, sources, etc.
        """
        vector_store = self._get_vector_store()
        stats = vector_store.get_stats()
        stats["sources"] = vector_store.list_sources()
        return stats

    def list_sources(self) -> list[str]:
        """
        List all document sources in the knowledge base.
        
        Returns:
            List of source paths.
        """
        vector_store = self._get_vector_store()
        return vector_store.list_sources()


def create_retriever(
    collection_name: str | None = None,
    persist_directory: str | Path | None = None,
) -> Retriever:
    """
    Create a retriever with custom settings.
    
    Args:
        collection_name: Optional collection name override.
        persist_directory: Optional persist directory override.
        
    Returns:
        Configured Retriever instance.
    """
    embedding_model = get_default_embeddings()
    vector_store = ChromaStore(
        collection_name=collection_name,
        persist_directory=persist_directory,
        embedding_model=embedding_model,
    )
    return Retriever(
        vector_store=vector_store,
        embedding_model=embedding_model,
    )
