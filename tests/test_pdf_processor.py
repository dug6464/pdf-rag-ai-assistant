"""Tests for PDF validation, text extraction, metadata, and chunking."""

from __future__ import annotations

import io
import unittest
from pathlib import Path

from pypdf import PdfWriter

from config import PROJECT_DIR
from pdf_processor import (
    PDFValidationError,
    split_documents_into_nodes,
    validate_and_extract_pdf,
)


def _build_text_pdf_bytes(pages: list[str]) -> bytes:
    """Build a minimal valid multi-page PDF with extractable text."""
    objects: list[tuple[int, bytes]] = []
    page_refs: list[str] = []
    font_obj_id = 3 + len(pages) * 2

    for idx, text in enumerate(pages):
        page_id = 3 + idx * 2
        content_id = 4 + idx * 2
        page_refs.append(f"{page_id} 0 R")
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin1")
        objects.append(
            (
                page_id,
                (
                    f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Contents {content_id} 0 R /Resources << /Font << /F1 {font_obj_id} 0 R >> >> >>"
                ).encode("ascii"),
            )
        )
        objects.append(
            (
                content_id,
                b"<< /Length "
                + str(len(stream)).encode("ascii")
                + b" >>\nstream\n"
                + stream
                + b"\nendstream",
            )
        )

    objects.append((1, b"<< /Type /Catalog /Pages 2 0 R >>"))
    objects.append(
        (
            2,
            f"<< /Type /Pages /Kids [{' '.join(page_refs)}] /Count {len(pages)} >>".encode(
                "ascii"
            ),
        )
    )
    objects.append((font_obj_id, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"))
    objects.sort(key=lambda item: item[0])

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj_id, body in objects:
        offsets.append(buf.tell())
        buf.write(f"{obj_id} 0 obj\n".encode("ascii") + body + b"\nendobj\n")

    xref_offset = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets[1:]:
        buf.write(f"{offset:010d} 00000 n \n".encode("ascii"))
    buf.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return buf.getvalue()


class TestPDFProcessor(unittest.TestCase):
    def test_extracts_real_sample_pdf_and_creates_chunks(self) -> None:
        sample_path = PROJECT_DIR / "data" / "java_multithreading_sample.pdf"
        self.assertTrue(sample_path.exists(), "Sample PDF must exist in data/")

        processed = validate_and_extract_pdf(
            filename=sample_path.name,
            file_bytes=sample_path.read_bytes(),
        )
        self.assertEqual(processed.filename, "java_multithreading_sample.pdf")
        self.assertEqual(processed.page_count, 2)
        self.assertEqual(processed.extracted_pages, 2)
        self.assertIn("thread", processed.preview_text.lower())

        nodes = split_documents_into_nodes(
            processed.documents,
            chunk_size=200,
            chunk_overlap=30,
        )
        self.assertGreater(len(nodes), 2)
        self.assertEqual(nodes[0].metadata["file_name"], "java_multithreading_sample.pdf")
        self.assertIn(nodes[0].metadata["page_label"], {"1", "2"})

    def test_extracts_generated_multipage_pdf(self) -> None:
        pdf_bytes = _build_text_pdf_bytes(
            [
                "Chapter one introduces vector search.",
                "Chapter two explains citation grounding.",
            ]
        )
        processed = validate_and_extract_pdf("guide.pdf", pdf_bytes)
        self.assertEqual(processed.page_count, 2)
        self.assertEqual(len(processed.documents), 2)
        self.assertEqual(processed.documents[0].metadata["page_label"], "1")
        self.assertEqual(processed.documents[1].metadata["page_label"], "2")

    def test_rejects_non_pdf_extension(self) -> None:
        with self.assertRaises(PDFValidationError):
            validate_and_extract_pdf("notes.txt", b"hello world")

    def test_rejects_empty_file(self) -> None:
        with self.assertRaises(PDFValidationError):
            validate_and_extract_pdf("empty.pdf", b"")

    def test_rejects_oversized_file(self) -> None:
        with self.assertRaises(PDFValidationError):
            validate_and_extract_pdf("big.pdf", b"%PDF-1.4\n" + b"0" * 50, max_file_size_bytes=20)

    def test_rejects_corrupted_pdf_bytes(self) -> None:
        with self.assertRaises(PDFValidationError):
            validate_and_extract_pdf("broken.pdf", b"%PDF-1.4\nnot-valid-pdf-objects")

    def test_rejects_blank_pdf_without_extractable_text(self) -> None:
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        buf = io.BytesIO()
        writer.write(buf)

        with self.assertRaises(PDFValidationError) as ctx:
            validate_and_extract_pdf("scanned.pdf", buf.getvalue())
        self.assertIn("no extractable text", str(ctx.exception).lower())

    def test_rejects_password_protected_pdf(self) -> None:
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        writer.encrypt("topsecret")
        buf = io.BytesIO()
        writer.write(buf)

        with self.assertRaises(PDFValidationError) as ctx:
            validate_and_extract_pdf("locked.pdf", buf.getvalue())
        self.assertIn("password-protected", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()
