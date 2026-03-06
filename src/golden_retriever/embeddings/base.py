"""
Abstract base class for embedding models.
Defines the interface that all embedding providers must implement.
"""

from abc import ABC, abstractmethod
from typing import Sequence


class EmbeddingModel(ABC):
    """Abstract base class for embedding models."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the embedding dimension for this model."""
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the model name/identifier."""
        pass

    @abstractmethod
    def embed_text(self, text: str) -> list[float]:
        """
        Generate an embedding vector for a single text.
        
        Args:
            text: The text to embed.
            
        Returns:
            A list of floats representing the embedding vector.
        """
        pass

    @abstractmethod
    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """
        Generate embeddings for multiple texts efficiently.
        
        Args:
            texts: A sequence of texts to embed.
            
        Returns:
            A list of embedding vectors, one per input text.
        """
        pass

    def embed_query(self, query: str) -> list[float]:
        """
        Generate an embedding for a search query.
        Some models have different behavior for queries vs documents.
        Default implementation just calls embed_text.
        
        Args:
            query: The search query to embed.
            
        Returns:
            The embedding vector for the query.
        """
        return self.embed_text(query)

    def embed_documents(self, documents: Sequence[str]) -> list[list[float]]:
        """
        Generate embeddings for documents (as opposed to queries).
        Some models have different behavior for queries vs documents.
        Default implementation just calls embed_batch.
        
        Args:
            documents: The document texts to embed.
            
        Returns:
            A list of embedding vectors.
        """
        return self.embed_batch(documents)
