"""PDF validation, text extraction, metadata tagging, and chunking."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from config import (
    ALLOWED_EXTENSIONS,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    MAX_FILE_SIZE_BYTES,
    MAX_FILE_SIZE_MB,
)


class PDFValidationError(ValueError):
    """Raised when an uploaded PDF fails validation or text extraction."""


@dataclass(frozen=True)
class ProcessedPDF:
    """Validated and extracted representation of a single PDF file."""

    doc_hash: str
    filename: str
    file_size: int
    page_count: int
    extracted_pages: int
    documents: List[Document]
    ref_doc_ids: List[str]
    preview_text: str


def sanitize_filename(filename: str) -> str:
    """Return a clean basename without directory traversal segments."""
    cleaned = Path(filename or "uploaded.pdf").name.strip()
    return cleaned or "uploaded.pdf"


def compute_file_hash(file_bytes: bytes) -> str:
    """Compute a deterministic SHA-256 hex digest for PDF bytes."""
    return hashlib.sha256(file_bytes).hexdigest()


def validate_and_extract_pdf(
    filename: str,
    file_bytes: bytes,
    max_file_size_bytes: int = MAX_FILE_SIZE_BYTES,
) -> ProcessedPDF:
    """Validate a PDF file and extract page-level LlamaIndex Documents.

    Raises PDFValidationError with a clear message for invalid types, empty
    files, oversized files, corrupted PDFs, locked PDFs, or image-only PDFs.
    """
    safe_name = sanitize_filename(filename)
    extension = Path(safe_name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise PDFValidationError(
            f"'{safe_name}' is not a supported file type. Please upload PDF (.pdf) files only."
        )

    if not file_bytes:
        raise PDFValidationError(f"'{safe_name}' is empty (0 bytes).")

    file_size = len(file_bytes)
    if file_size > max_file_size_bytes:
        max_mb = max_file_size_bytes // (1024 * 1024) or MAX_FILE_SIZE_MB
        raise PDFValidationError(
            f"'{safe_name}' exceeds the {max_mb} MB per-file limit "
            f"({file_size / (1024 * 1024):.1f} MB)."
        )

    if not file_bytes.lstrip().startswith(b"%PDF"):
        raise PDFValidationError(
            f"'{safe_name}' does not have a valid PDF header and may be corrupted."
        )

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except PdfReadError as exc:
        raise PDFValidationError(
            f"'{safe_name}' could not be read as a valid PDF ({exc})."
        ) from exc
    except Exception as exc:
        raise PDFValidationError(
            f"Failed to open '{safe_name}': {exc}"
        ) from exc

    if reader.is_encrypted:
        try:
            decrypt_result = reader.decrypt("")
            if decrypt_result == 0:
                raise PDFValidationError(
                    f"'{safe_name}' is password-protected. Please upload an unlocked PDF."
                )
        except PDFValidationError:
            raise
        except Exception as exc:
            raise PDFValidationError(
                f"'{safe_name}' is encrypted and could not be unlocked ({exc})."
            ) from exc

    try:
        total_pages = len(reader.pages)
    except Exception as exc:
        raise PDFValidationError(
            f"'{safe_name}' has unreadable page structure ({exc})."
        ) from exc

    if total_pages == 0:
        raise PDFValidationError(f"'{safe_name}' contains 0 pages.")

    doc_hash = compute_file_hash(file_bytes)
    documents: List[Document] = []
    ref_doc_ids: List[str] = []
    preview_parts: List[str] = []

    for page_index, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:
            raise PDFValidationError(
                f"Failed to extract text from page {page_index} of '{safe_name}': {exc}"
            ) from exc

        cleaned_text = raw_text.strip()
        if not cleaned_text:
            continue

        ref_doc_id = f"{doc_hash[:16]}_p{page_index}"
        ref_doc_ids.append(ref_doc_id)

        if len(preview_parts) < 2:
            preview_parts.append(cleaned_text[:300])

        document = Document(
            text=cleaned_text,
            id_=ref_doc_id,
            metadata={
                "file_name": safe_name,
                "page_label": str(page_index),
                "page_number": page_index,
                "total_pages": total_pages,
                "doc_hash": doc_hash,
            },
            excluded_embed_metadata_keys=[
                "file_name",
                "page_label",
                "page_number",
                "total_pages",
                "doc_hash",
            ],
            excluded_llm_metadata_keys=[
                "doc_hash",
                "total_pages",
            ],
        )
        documents.append(document)

    if not documents:
        raise PDFValidationError(
            f"No extractable text was found in '{safe_name}'. "
            "If this is a scanned or image-only PDF, please run OCR on it first."
        )

    return ProcessedPDF(
        doc_hash=doc_hash,
        filename=safe_name,
        file_size=file_size,
        page_count=total_pages,
        extracted_pages=len(documents),
        documents=documents,
        ref_doc_ids=ref_doc_ids,
        preview_text="\n".join(preview_parts)[:500],
    )


def create_text_splitter(
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> SentenceSplitter:
    """Create a SentenceSplitter with sensible RAG defaults."""
    return SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def split_documents_into_nodes(
    documents: Sequence[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[BaseNode]:
    """Split extracted PDF Documents into overlapping text chunks (nodes)."""
    if not documents:
        return []
    splitter = create_text_splitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.get_nodes_from_documents(list(documents))


def format_file_size(num_bytes: int) -> str:
    """Format byte size into a beginner-friendly human-readable string."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def build_combined_documents(processed_pdfs: Iterable[ProcessedPDF]) -> List[Document]:
    """Flatten extracted Documents from multiple ProcessedPDF records."""
    combined: List[Document] = []
    for pdf in processed_pdfs:
        combined.extend(pdf.documents)
    return combined
