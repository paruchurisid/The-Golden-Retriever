"""Embedding models module."""

from golden_retriever.embeddings.base import EmbeddingModel
from golden_retriever.embeddings.sentence_transformer import (
    SentenceTransformerEmbeddings,
    get_default_embeddings,
)

__all__ = ["EmbeddingModel", "SentenceTransformerEmbeddings", "get_default_embeddings"]
