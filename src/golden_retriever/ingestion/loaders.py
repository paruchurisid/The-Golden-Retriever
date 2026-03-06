"""
Document loaders for various file formats.
Supports PDF, Markdown, plain text, and directory loading.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator
import hashlib


@dataclass
class Document:
    """Represents a loaded document with text content and metadata."""

    content: str
    metadata: dict = field(default_factory=dict)

    @property
    def source(self) -> str:
        """Get the source path of the document."""
        return self.metadata.get("source", "unknown")

    @property
    def doc_id(self) -> str:
        """Generate a unique ID for this document based on source and content hash."""
        content_hash = hashlib.md5(self.content.encode()).hexdigest()[:8]
        source_hash = hashlib.md5(self.source.encode()).hexdigest()[:8]
        return f"{source_hash}_{content_hash}"


class BaseLoader(ABC):
    """Abstract base class for document loaders."""

    @abstractmethod
    def load(self) -> list[Document]:
        """Load and return documents from the source."""
        pass

    @abstractmethod
    def lazy_load(self) -> Iterator[Document]:
        """Lazily load documents one at a time."""
        pass


class TextLoader(BaseLoader):
    """Loader for plain text files."""

    def __init__(self, file_path: str | Path, encoding: str = "utf-8"):
        self.file_path = Path(file_path)
        self.encoding = encoding

    def load(self) -> list[Document]:
        """Load the text file and return as a single document."""
        return list(self.lazy_load())

    def lazy_load(self) -> Iterator[Document]:
        """Lazily load the text file."""
        if not self.file_path.exists():
            raise FileNotFoundError(f"File not found: {self.file_path}")

        content = self.file_path.read_text(encoding=self.encoding)
        yield Document(
            content=content,
            metadata={
                "source": str(self.file_path.resolve()),
                "file_name": self.file_path.name,
                "file_type": "text",
            },
        )


class MarkdownLoader(BaseLoader):
    """Loader for Markdown files."""

    def __init__(self, file_path: str | Path, encoding: str = "utf-8"):
        self.file_path = Path(file_path)
        self.encoding = encoding

    def load(self) -> list[Document]:
        """Load the markdown file and return as a single document."""
        return list(self.lazy_load())

    def lazy_load(self) -> Iterator[Document]:
        """Lazily load the markdown file."""
        if not self.file_path.exists():
            raise FileNotFoundError(f"File not found: {self.file_path}")

        content = self.file_path.read_text(encoding=self.encoding)
        yield Document(
            content=content,
            metadata={
                "source": str(self.file_path.resolve()),
                "file_name": self.file_path.name,
                "file_type": "markdown",
            },
        )


class PDFLoader(BaseLoader):
    """Loader for PDF files using pypdf."""

    def __init__(self, file_path: str | Path):
        self.file_path = Path(file_path)

    def load(self) -> list[Document]:
        """Load the PDF and return documents (one per page or combined)."""
        return list(self.lazy_load())

    def lazy_load(self) -> Iterator[Document]:
        """Lazily load pages from the PDF."""
        if not self.file_path.exists():
            raise FileNotFoundError(f"File not found: {self.file_path}")

        try:
            from pypdf import PdfReader
        except ImportError:
            raise ImportError("pypdf is required for PDF loading. Install with: pip install pypdf")

        reader = PdfReader(self.file_path)

        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            if text and text.strip():
                yield Document(
                    content=text,
                    metadata={
                        "source": str(self.file_path.resolve()),
                        "file_name": self.file_path.name,
                        "file_type": "pdf",
                        "page_number": page_num,
                        "total_pages": len(reader.pages),
                    },
                )


class DirectoryLoader(BaseLoader):
    """Loader that recursively loads all supported documents from a directory."""

    SUPPORTED_EXTENSIONS = {
        ".txt": TextLoader,
        ".md": MarkdownLoader,
        ".markdown": MarkdownLoader,
        ".pdf": PDFLoader,
    }

    def __init__(
        self,
        directory_path: str | Path,
        glob_pattern: str = "**/*",
        recursive: bool = True,
    ):
        self.directory_path = Path(directory_path)
        self.glob_pattern = glob_pattern
        self.recursive = recursive

    def load(self) -> list[Document]:
        """Load all documents from the directory."""
        return list(self.lazy_load())

    def lazy_load(self) -> Iterator[Document]:
        """Lazily load documents from the directory."""
        if not self.directory_path.exists():
            raise FileNotFoundError(f"Directory not found: {self.directory_path}")

        if not self.directory_path.is_dir():
            raise ValueError(f"Path is not a directory: {self.directory_path}")

        pattern = self.glob_pattern if self.recursive else self.glob_pattern.replace("**", "*")

        for file_path in self.directory_path.glob(pattern):
            if file_path.is_file():
                loader_class = self.SUPPORTED_EXTENSIONS.get(file_path.suffix.lower())
                if loader_class:
                    try:
                        loader = loader_class(file_path)
                        yield from loader.lazy_load()
                    except Exception as e:
                        print(f"Warning: Failed to load {file_path}: {e}")


def load_document(path: str | Path) -> list[Document]:
    """
    Convenience function to load a document from any supported path.
    Automatically selects the appropriate loader based on file type.
    """
    path = Path(path)

    if path.is_dir():
        return DirectoryLoader(path).load()

    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return PDFLoader(path).load()
    elif suffix in (".md", ".markdown"):
        return MarkdownLoader(path).load()
    elif suffix == ".txt":
        return TextLoader(path).load()
    else:
        # Default to text loader for unknown extensions
        return TextLoader(path).load()
