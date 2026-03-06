"""
Sentence Transformers embedding implementation.
Uses local models from the sentence-transformers library.
"""

from typing import Sequence

from golden_retriever.embeddings.base import EmbeddingModel
from golden_retriever.config import settings


class SentenceTransformerEmbeddings(EmbeddingModel):
    """
    Embedding model using sentence-transformers.
    Runs locally without requiring API keys.
    """

    # Known model dimensions for common models
    MODEL_DIMENSIONS = {
        "all-MiniLM-L6-v2": 384,
        "all-MiniLM-L12-v2": 384,
        "all-mpnet-base-v2": 768,
        "multi-qa-MiniLM-L6-cos-v1": 384,
        "multi-qa-mpnet-base-dot-v1": 768,
        "paraphrase-MiniLM-L6-v2": 384,
        "paraphrase-mpnet-base-v2": 768,
    }

    def __init__(self, model_name: str | None = None, device: str | None = None):
        """
        Initialize the sentence transformer embedding model.
        
        Args:
            model_name: The name of the model to use. Defaults to settings.embedding_model.
            device: The device to run on ('cpu', 'cuda', etc.). Auto-detected if None.
        """
        self._model_name = model_name or settings.embedding_model
        self._device = device
        self._model = None
        self._dimension = None

    def _load_model(self):
        """Lazy load the model on first use."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                raise ImportError(
                    "sentence-transformers is required for local embeddings. "
                    "Install with: pip install sentence-transformers"
                )

            self._model = SentenceTransformer(self._model_name, device=self._device)
            self._dimension = self._model.get_sentence_embedding_dimension()

    @property
    def dimension(self) -> int:
        """Return the embedding dimension for this model."""
        if self._dimension is None:
            # Try to get from known dimensions first to avoid loading model
            if self._model_name in self.MODEL_DIMENSIONS:
                return self.MODEL_DIMENSIONS[self._model_name]
            # Otherwise load model to get dimension
            self._load_model()
        return self._dimension

    @property
    def model_name(self) -> str:
        """Return the model name."""
        return self._model_name

    def embed_text(self, text: str) -> list[float]:
        """Generate an embedding for a single text."""
        self._load_model()
        embedding = self._model.encode(text, convert_to_numpy=True)
        return embedding.tolist()

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts efficiently."""
        if not texts:
            return []

        self._load_model()
        embeddings = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 100,
            batch_size=32,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding for a search query."""
        return self.embed_text(query)

    def embed_documents(self, documents: Sequence[str]) -> list[list[float]]:
        """Generate embeddings for documents."""
        return self.embed_batch(documents)


def get_default_embeddings() -> SentenceTransformerEmbeddings:
    """Get the default embedding model based on settings."""
    return SentenceTransformerEmbeddings(model_name=settings.embedding_model)
