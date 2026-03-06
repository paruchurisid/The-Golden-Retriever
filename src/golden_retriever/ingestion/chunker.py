"""
Text chunking for document processing.
Splits documents into semantically meaningful chunks for embedding.
"""

from dataclasses import dataclass, field
from typing import Sequence
import hashlib
import re

from golden_retriever.ingestion.loaders import Document
from golden_retriever.config import settings


@dataclass
class Chunk:
    """Represents a chunk of text from a document."""

    content: str
    metadata: dict = field(default_factory=dict)

    @property
    def chunk_id(self) -> str:
        """Get the unique ID for this chunk."""
        return self.metadata.get("chunk_id", "")

    @property
    def source(self) -> str:
        """Get the source document path."""
        return self.metadata.get("source", "unknown")

    def __len__(self) -> int:
        return len(self.content)


class Chunker:
    """
    Splits documents into chunks with configurable size and overlap.
    Uses recursive character splitting to preserve semantic boundaries.
    """

    DEFAULT_SEPARATORS = [
        "\n\n",  # Paragraph breaks
        "\n",    # Line breaks
        ". ",    # Sentence breaks
        "? ",    # Question marks
        "! ",    # Exclamation marks
        "; ",    # Semicolons
        ", ",    # Commas
        " ",     # Words
        "",      # Characters (last resort)
    ]

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        separators: list[str] | None = None,
        length_function: callable = len,
    ):
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.separators = separators or self.DEFAULT_SEPARATORS
        self.length_function = length_function

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")

    def chunk_documents(self, documents: Sequence[Document]) -> list[Chunk]:
        """Split multiple documents into chunks."""
        all_chunks = []
        for doc in documents:
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)
        return all_chunks

    def chunk_document(self, document: Document) -> list[Chunk]:
        """Split a single document into chunks."""
        text = document.content
        if not text or not text.strip():
            return []

        text_chunks = self._split_text(text)
        chunks = []

        for i, chunk_text in enumerate(text_chunks):
            chunk_id = self._generate_chunk_id(document, i)
            metadata = {
                **document.metadata,
                "chunk_id": chunk_id,
                "chunk_index": i,
                "total_chunks": len(text_chunks),
            }
            chunks.append(Chunk(content=chunk_text, metadata=metadata))

        return chunks

    def _split_text(self, text: str) -> list[str]:
        """Recursively split text using the separator hierarchy."""
        return self._split_text_recursive(text, self.separators)

    def _split_text_recursive(self, text: str, separators: list[str]) -> list[str]:
        """Split text recursively, trying each separator in order."""
        final_chunks = []

        separator = separators[-1]
        new_separators = []

        for i, sep in enumerate(separators):
            if sep == "":
                separator = sep
                break
            if sep in text:
                separator = sep
                new_separators = separators[i + 1:]
                break

        splits = self._split_by_separator(text, separator)

        good_splits = []
        for split in splits:
            if self.length_function(split) < self.chunk_size:
                good_splits.append(split)
            else:
                if good_splits:
                    merged = self._merge_splits(good_splits, separator)
                    final_chunks.extend(merged)
                    good_splits = []

                if not new_separators:
                    final_chunks.append(split)
                else:
                    other_chunks = self._split_text_recursive(split, new_separators)
                    final_chunks.extend(other_chunks)

        if good_splits:
            merged = self._merge_splits(good_splits, separator)
            final_chunks.extend(merged)

        return final_chunks

    def _split_by_separator(self, text: str, separator: str) -> list[str]:
        """Split text by separator, keeping the separator with the preceding chunk."""
        if separator:
            splits = text.split(separator)
            result = []
            for i, split in enumerate(splits):
                if i < len(splits) - 1:
                    result.append(split + separator)
                elif split:
                    result.append(split)
            return result
        else:
            return list(text)

    def _merge_splits(self, splits: list[str], separator: str) -> list[str]:
        """Merge small splits into chunks respecting size limits and overlap."""
        chunks = []
        current_chunk = []
        current_length = 0

        for split in splits:
            split_length = self.length_function(split)

            if current_length + split_length > self.chunk_size and current_chunk:
                chunk_text = "".join(current_chunk).strip()
                if chunk_text:
                    chunks.append(chunk_text)

                # Handle overlap by keeping some content from the end
                while current_chunk and current_length > self.chunk_overlap:
                    removed = current_chunk.pop(0)
                    current_length -= self.length_function(removed)

            current_chunk.append(split)
            current_length += split_length

        if current_chunk:
            chunk_text = "".join(current_chunk).strip()
            if chunk_text:
                chunks.append(chunk_text)

        return chunks

    def _generate_chunk_id(self, document: Document, chunk_index: int) -> str:
        """Generate a unique ID for a chunk."""
        source = document.metadata.get("source", "unknown")
        page = document.metadata.get("page_number", 0)
        unique_string = f"{source}:{page}:{chunk_index}"
        return hashlib.md5(unique_string.encode()).hexdigest()[:12]


def chunk_text(text: str, chunk_size: int | None = None, chunk_overlap: int | None = None) -> list[str]:
    """
    Convenience function to chunk raw text.
    Returns a list of text strings.
    """
    doc = Document(content=text, metadata={"source": "raw_text"})
    chunker = Chunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = chunker.chunk_document(doc)
    return [c.content for c in chunks]
