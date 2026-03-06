"""
ChromaDB vector store implementation.
Handles storage and retrieval of document embeddings.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from golden_retriever.config import settings
from golden_retriever.embeddings import EmbeddingModel, get_default_embeddings
from golden_retriever.ingestion import Chunk


@dataclass
class SearchResult:
    """Represents a search result from the vector store."""

    id: str
    content: str
    metadata: dict
    score: float

    @property
    def source(self) -> str:
        """Get the source document path."""
        return self.metadata.get("source", "unknown")


class ChromaStore:
    """
    Vector store using ChromaDB for persistent storage.
    Handles adding, searching, and managing document embeddings.
    """

    def __init__(
        self,
        collection_name: str | None = None,
        persist_directory: str | Path | None = None,
        embedding_model: EmbeddingModel | None = None,
    ):
        """
        Initialize the ChromaDB store.
        
        Args:
            collection_name: Name of the collection. Defaults to settings.collection_name.
            persist_directory: Directory to persist data. Defaults to settings.chroma_persist_dir.
            embedding_model: Embedding model to use. Defaults to SentenceTransformer.
        """
        self._collection_name = collection_name or settings.collection_name
        self._persist_directory = Path(persist_directory or settings.chroma_persist_dir)
        self._embedding_model = embedding_model
        self._client = None
        self._collection = None

    def _get_embedding_model(self) -> EmbeddingModel:
        """Get or create the embedding model."""
        if self._embedding_model is None:
            self._embedding_model = get_default_embeddings()
        return self._embedding_model

    def _get_client(self):
        """Lazy load the ChromaDB client."""
        if self._client is None:
            try:
                import chromadb
                from chromadb.config import Settings as ChromaSettings
            except ImportError:
                raise ImportError(
                    "chromadb is required for vector storage. "
                    "Install with: pip install chromadb"
                )

            self._persist_directory.mkdir(parents=True, exist_ok=True)

            self._client = chromadb.PersistentClient(
                path=str(self._persist_directory),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
        return self._client

    def _get_collection(self):
        """Get or create the collection."""
        if self._collection is None:
            client = self._get_client()
            self._collection = client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"},  # Use cosine similarity
            )
        return self._collection

    def add_chunks(self, chunks: Sequence[Chunk]) -> list[str]:
        """
        Add chunks to the vector store.
        
        Args:
            chunks: Sequence of Chunk objects to add.
            
        Returns:
            List of IDs assigned to the chunks.
        """
        if not chunks:
            return []

        collection = self._get_collection()
        embedding_model = self._get_embedding_model()

        texts = [chunk.content for chunk in chunks]
        embeddings = embedding_model.embed_documents(texts)
        ids = [chunk.chunk_id for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]

        # ChromaDB requires unique IDs, so we handle duplicates
        existing = set()
        try:
            existing_docs = collection.get(ids=ids)
            existing = set(existing_docs["ids"])
        except Exception:
            pass

        # Filter out existing IDs
        new_indices = [i for i, id_ in enumerate(ids) if id_ not in existing]

        if new_indices:
            collection.add(
                ids=[ids[i] for i in new_indices],
                embeddings=[embeddings[i] for i in new_indices],
                documents=[texts[i] for i in new_indices],
                metadatas=[metadatas[i] for i in new_indices],
            )

        return ids

    def add_texts(
        self,
        texts: Sequence[str],
        metadatas: Sequence[dict] | None = None,
        ids: Sequence[str] | None = None,
    ) -> list[str]:
        """
        Add raw texts to the vector store.
        
        Args:
            texts: Texts to add.
            metadatas: Optional metadata for each text.
            ids: Optional IDs for each text. Auto-generated if not provided.
            
        Returns:
            List of IDs assigned to the texts.
        """
        import hashlib

        if not texts:
            return []

        collection = self._get_collection()
        embedding_model = self._get_embedding_model()

        embeddings = embedding_model.embed_documents(texts)

        if ids is None:
            ids = [
                hashlib.md5(f"{text}:{i}".encode()).hexdigest()[:12]
                for i, text in enumerate(texts)
            ]

        if metadatas is None:
            metadatas = [{} for _ in texts]

        collection.add(
            ids=list(ids),
            embeddings=embeddings,
            documents=list(texts),
            metadatas=list(metadatas),
        )

        return list(ids)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        filter_metadata: dict | None = None,
    ) -> list[SearchResult]:
        """
        Search for similar documents.
        
        Args:
            query: The search query.
            top_k: Number of results to return. Defaults to settings.top_k.
            filter_metadata: Optional metadata filter.
            
        Returns:
            List of SearchResult objects sorted by relevance.
        """
        top_k = top_k or settings.top_k
        collection = self._get_collection()
        embedding_model = self._get_embedding_model()

        query_embedding = embedding_model.embed_query(query)

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filter_metadata,
            include=["documents", "metadatas", "distances"],
        )

        search_results = []
        if results["ids"] and results["ids"][0]:
            for i, id_ in enumerate(results["ids"][0]):
                # ChromaDB returns distance, we convert to similarity score
                # For cosine distance: similarity = 1 - distance
                distance = results["distances"][0][i] if results["distances"] else 0
                score = 1 - distance

                search_results.append(
                    SearchResult(
                        id=id_,
                        content=results["documents"][0][i] if results["documents"] else "",
                        metadata=results["metadatas"][0][i] if results["metadatas"] else {},
                        score=score,
                    )
                )

        return search_results

    def search_by_embedding(
        self,
        embedding: list[float],
        top_k: int | None = None,
        filter_metadata: dict | None = None,
    ) -> list[SearchResult]:
        """
        Search using a pre-computed embedding vector.
        
        Args:
            embedding: The embedding vector to search with.
            top_k: Number of results to return.
            filter_metadata: Optional metadata filter.
            
        Returns:
            List of SearchResult objects.
        """
        top_k = top_k or settings.top_k
        collection = self._get_collection()

        results = collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            where=filter_metadata,
            include=["documents", "metadatas", "distances"],
        )

        search_results = []
        if results["ids"] and results["ids"][0]:
            for i, id_ in enumerate(results["ids"][0]):
                distance = results["distances"][0][i] if results["distances"] else 0
                score = 1 - distance

                search_results.append(
                    SearchResult(
                        id=id_,
                        content=results["documents"][0][i] if results["documents"] else "",
                        metadata=results["metadatas"][0][i] if results["metadatas"] else {},
                        score=score,
                    )
                )

        return search_results

    def delete(self, ids: Sequence[str]) -> None:
        """
        Delete documents by ID.
        
        Args:
            ids: List of document IDs to delete.
        """
        if not ids:
            return

        collection = self._get_collection()
        collection.delete(ids=list(ids))

    def delete_by_source(self, source: str) -> int:
        """
        Delete all documents from a specific source.
        
        Args:
            source: The source path to delete documents from.
            
        Returns:
            Number of documents deleted.
        """
        collection = self._get_collection()

        # Get all documents with this source
        results = collection.get(
            where={"source": source},
            include=["metadatas"],
        )

        if results["ids"]:
            collection.delete(ids=results["ids"])
            return len(results["ids"])

        return 0

    def delete_collection(self) -> None:
        """Delete the entire collection."""
        client = self._get_client()
        try:
            client.delete_collection(name=self._collection_name)
            self._collection = None
        except Exception:
            pass

    def get_stats(self) -> dict[str, Any]:
        """
        Get statistics about the vector store.
        
        Returns:
            Dictionary with collection statistics.
        """
        collection = self._get_collection()

        return {
            "collection_name": self._collection_name,
            "count": collection.count(),
            "persist_directory": str(self._persist_directory),
        }

    def list_sources(self) -> list[str]:
        """
        List all unique document sources in the collection.
        
        Returns:
            List of source paths.
        """
        collection = self._get_collection()
        results = collection.get(include=["metadatas"])

        sources = set()
        if results["metadatas"]:
            for metadata in results["metadatas"]:
                if metadata and "source" in metadata:
                    sources.add(metadata["source"])

        return sorted(sources)

    def get_by_source(self, source: str) -> list[SearchResult]:
        """
        Get all documents from a specific source.
        
        Args:
            source: The source path to get documents from.
            
        Returns:
            List of SearchResult objects (without scores).
        """
        collection = self._get_collection()

        results = collection.get(
            where={"source": source},
            include=["documents", "metadatas"],
        )

        search_results = []
        if results["ids"]:
            for i, id_ in enumerate(results["ids"]):
                search_results.append(
                    SearchResult(
                        id=id_,
                        content=results["documents"][i] if results["documents"] else "",
                        metadata=results["metadatas"][i] if results["metadatas"] else {},
                        score=0.0,  # No score for direct retrieval
                    )
                )

        return search_results
