from dataclasses import dataclass
from typing import List, Optional

from pypdf import PdfReader

from app.models import Document


@dataclass(frozen=True)
class ExtractedPage:
    """
    Represents extracted text from a single page (or a whole file if page is not applicable).
    """

    page: Optional[int]
    text: str


class DocumentTextExtractor:
    """
    Extracts text from supported document types.

    Supported:
        - text/plain (txt)
        - text/markdown (md) or .md files
        - application/pdf (pdf)

    Note:
        For PDFs, extraction quality depends on the PDF structure.
        Scanned PDFs will likely produce empty text without OCR.
    """

    @staticmethod
    def extract(document: Document) -> List[ExtractedPage]:
        """
        Extract text from a Document.

        Args:
            document (Document): Uploaded document model instance.

        Returns:
            List[ExtractedPage]: A list of extracted pages (or one item for plain text files).

        Raises:
            ValueError: If the document type is not supported.
        """
        path = document.file.path
        filename = (document.file.name or "").lower()
        content_type = (document.content_type or "").lower()

        if content_type == "application/pdf" or filename.endswith(".pdf"):
            return DocumentTextExtractor._extract_pdf(path)

        if content_type == "text/plain" or filename.endswith(".txt"):
            return [ExtractedPage(page=None, text=DocumentTextExtractor._read_text_file(path))]

        if content_type in {"text/markdown", "text/x-markdown"} or filename.endswith(".md"):
            return [ExtractedPage(page=None, text=DocumentTextExtractor._read_text_file(path))]

        raise ValueError(f"Unsupported document type. content_type={document.content_type}, name={document.file.name}")

    @staticmethod
    def _read_text_file(path: str) -> str:
        """
        Read a UTF-8 text file.

        Args:
            path (str): Absolute path to file.

        Returns:
            str: File content as text.
        """
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()

    @staticmethod
    def _extract_pdf(path: str) -> List[ExtractedPage]:
        """
        Extract text from a PDF file using pypdf.

        Args:
            path (str): Absolute path to PDF.

        Returns:
            List[ExtractedPage]: One entry per page.
        """
        reader = PdfReader(path)
        pages: List[ExtractedPage] = []

        for idx, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            pages.append(ExtractedPage(page=idx + 1, text=text))

        return pages
