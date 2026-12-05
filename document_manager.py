"""Persistent document registry and LlamaIndex vector store management."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.base.embeddings.base import BaseEmbedding

from config import (
    AppConfig,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    get_config,
)
from pdf_processor import (
    PDFValidationError,
    ProcessedPDF,
    sanitize_filename,
    split_documents_into_nodes,
    validate_and_extract_pdf,
)

INDEX_PERSISTENCE_FILES = (
    "default__vector_store.json",
    "docstore.json",
    "graph_store.json",
    "image__vector_store.json",
    "index_store.json",
)


@dataclass
class DocumentRecord:
    """Metadata describing a single indexed PDF in the knowledge base."""

    doc_hash: str
    filename: str
    file_size: int
    page_count: int
    extracted_pages: int
    chunk_count: int
    ref_doc_ids: List[str] = field(default_factory=list)
    added_at: str = ""
    stored_pdf_name: str = ""
    preview_text: str = ""

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "DocumentRecord":
        return cls(
            doc_hash=str(data.get("doc_hash", "")),
            filename=str(data.get("filename", "Unknown.pdf")),
            file_size=int(data.get("file_size", 0)),
            page_count=int(data.get("page_count", 0)),
            extracted_pages=int(data.get("extracted_pages", 0)),
            chunk_count=int(data.get("chunk_count", 0)),
            ref_doc_ids=[str(x) for x in data.get("ref_doc_ids", [])],
            added_at=str(data.get("added_at", "")),
            stored_pdf_name=str(data.get("stored_pdf_name", "")),
            preview_text=str(data.get("preview_text", "")),
        )


@dataclass
class FileProcessOutcome:
    """Result for an individual PDF file during batch upload/processing."""

    filename: str
    status: str  # "added" | "updated" | "skipped_duplicate" | "error"
    message: str
    page_count: int = 0
    chunk_count: int = 0


@dataclass
class BatchProcessResult:
    """Aggregate result for processing multiple uploaded PDFs."""

    outcomes: List[FileProcessOutcome] = field(default_factory=list)
    added_count: int = 0
    updated_count: int = 0
    skipped_count: int = 0
    error_count: int = 0


class DocumentManager:
    """Manages persistent PDFs, manifest tracking, and VectorStoreIndex lifecycle."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or get_config()
        self.storage_dir = self.config.storage_dir
        self.managed_pdfs_dir = self.config.managed_pdfs_dir
        self.manifest_path = self.config.manifest_path
        self.records: Dict[str, DocumentRecord] = {}

    def ensure_directories(self) -> None:
        """Create local storage directories if they do not exist."""
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.managed_pdfs_dir.mkdir(parents=True, exist_ok=True)

    def has_persisted_index_files(self) -> bool:
        """Return True if core LlamaIndex persistence files exist in storage."""
        docstore_file = self.storage_dir / "docstore.json"
        index_file = self.storage_dir / "index_store.json"
        vector_file = self.storage_dir / "default__vector_store.json"
        return docstore_file.exists() and index_file.exists() and vector_file.exists()

    def load_manifest(self) -> Dict[str, DocumentRecord]:
        """Load the tracked document manifest from disk safely."""
        if not self.manifest_path.exists():
            self.records = {}
            return self.records

        try:
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            docs_raw = raw.get("documents", {}) if isinstance(raw, dict) else {}
            loaded: Dict[str, DocumentRecord] = {}
            for doc_hash, item in docs_raw.items():
                if isinstance(item, dict):
                    record = DocumentRecord.from_dict(item)
                    if record.doc_hash:
                        loaded[record.doc_hash] = record
            self.records = loaded
        except Exception:
            self.records = {}
        return self.records

    def save_manifest(self) -> None:
        """Persist the document manifest atomically."""
        self.ensure_directories()
        payload = {
            "version": 1,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "documents": {
                doc_hash: record.to_dict()
                for doc_hash, record in self.records.items()
            },
        }
        temp_path = self.manifest_path.with_suffix(".json.tmp")
        temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temp_path.replace(self.manifest_path)

    def _clear_index_files(self) -> None:
        """Remove LlamaIndex persistence files without touching managed PDFs."""
        for filename in INDEX_PERSISTENCE_FILES:
            target = self.storage_dir / filename
            if target.exists():
                target.unlink()

    def _save_managed_pdf(self, doc_hash: str, filename: str, file_bytes: bytes) -> str:
        """Save a local copy of an uploaded PDF so the index can be rebuilt later."""
        self.ensure_directories()
        safe_name = sanitize_filename(filename)
        stored_name = f"{doc_hash[:16]}_{safe_name}"
        target = self.managed_pdfs_dir / stored_name
        if not target.exists():
            target.write_bytes(file_bytes)
        return stored_name

    def _delete_managed_pdf(self, stored_pdf_name: str) -> None:
        """Delete a stored PDF copy if present."""
        if not stored_pdf_name:
            return
        target = self.managed_pdfs_dir / stored_pdf_name
        if target.exists():
            target.unlink()

    def _bootstrap_manifest_from_index(self, index: VectorStoreIndex) -> None:
        """Populate manifest from an existing LlamaIndex (e.g., created by main.py)."""
        ref_docs = index.docstore.get_all_ref_doc_info()
        if not ref_docs:
            self.records = {}
            self.save_manifest()
            return

        grouped: Dict[str, Dict[str, object]] = {}
        for ref_doc_id, ref_info in ref_docs.items():
            metadata = getattr(ref_info, "metadata", {}) or {}
            filename = str(
                metadata.get("file_name")
                or metadata.get("filename")
                or Path(str(metadata.get("file_path", "Existing_Document.pdf"))).name
            )
            bucket = grouped.setdefault(
                filename,
                {
                    "ref_doc_ids": [],
                    "node_ids": [],
                    "file_size": int(metadata.get("file_size", 0) or 0),
                    "pages": set(),
                    "doc_hash": str(metadata.get("doc_hash", "")),
                    "file_path": metadata.get("file_path"),
                },
            )
            bucket["ref_doc_ids"].append(ref_doc_id)
            bucket["node_ids"].extend(getattr(ref_info, "node_ids", []) or [])
            page_label = metadata.get("page_label") or metadata.get("page_number")
            if page_label is not None:
                bucket["pages"].add(str(page_label))

        now_iso = datetime.now(timezone.utc).isoformat()
        bootstrapped: Dict[str, DocumentRecord] = {}
        for filename, info in grouped.items():
            doc_hash = str(info["doc_hash"])
            stored_pdf_name = ""
            file_size = int(info["file_size"])

            candidate_paths = []
            if info["file_path"]:
                candidate_paths.append(Path(str(info["file_path"])))
            candidate_paths.append(self.config.data_dir / filename)

            for candidate in candidate_paths:
                if candidate.exists() and candidate.is_file():
                    raw_bytes = candidate.read_bytes()
                    doc_hash = hashlib.sha256(raw_bytes).hexdigest()
                    file_size = len(raw_bytes)
                    stored_pdf_name = self._save_managed_pdf(doc_hash, filename, raw_bytes)
                    break

            if not doc_hash:
                doc_hash = hashlib.sha256(filename.encode("utf-8")).hexdigest()

            page_count = max(len(info["pages"]), 1)
            bootstrapped[doc_hash] = DocumentRecord(
                doc_hash=doc_hash,
                filename=filename,
                file_size=file_size,
                page_count=page_count,
                extracted_pages=page_count,
                chunk_count=len(info["node_ids"]),
                ref_doc_ids=list(info["ref_doc_ids"]),
                added_at=now_iso,
                stored_pdf_name=stored_pdf_name,
                preview_text="",
            )

        self.records = bootstrapped
        self.save_manifest()

    def load_knowledge_base(
        self,
        embed_model: BaseEmbedding,
    ) -> Tuple[Optional[VectorStoreIndex], Dict[str, DocumentRecord], Optional[str]]:
        """Load persisted index and manifest from disk.

        Returns (index, records, warning_message). Handles missing or corrupted
        storage gracefully without raising unhandled crashes.
        """
        self.load_manifest()

        if not self.has_persisted_index_files():
            if self.records:
                return (
                    None,
                    self.records,
                    "Vector index files are missing from storage. Click 'Rebuild Index' to restore from saved PDFs.",
                )
            return None, self.records, None

        try:
            storage_context = StorageContext.from_defaults(
                persist_dir=str(self.storage_dir)
            )
            index = load_index_from_storage(
                storage_context,
                embed_model=embed_model,
            )
        except Exception as exc:
            self._clear_index_files()
            if self.records:
                return (
                    None,
                    self.records,
                    f"Saved vector storage appeared corrupted ({exc}). Click 'Rebuild Index' to recover.",
                )
            return (
                None,
                {},
                f"Saved vector storage was corrupted and reset ({exc}). Please re-upload your PDFs.",
            )

        if not self.manifest_path.exists():
            self._bootstrap_manifest_from_index(index)

        # If manifest was empty after bootstrap and index has no docs, return None
        if not self.records and len(index.docstore.docs) == 0:
            return None, {}, None

        return index, self.records, None

    def _find_by_filename(self, filename: str) -> Optional[DocumentRecord]:
        """Locate an existing record by filename (case-insensitive on Windows)."""
        target = sanitize_filename(filename).lower()
        for record in self.records.values():
            if record.filename.lower() == target:
                return record
        return None

    def _delete_ref_docs_from_index(
        self,
        index: VectorStoreIndex,
        ref_doc_ids: Sequence[str],
    ) -> None:
        """Delete all reference documents and associated vectors from the index."""
        for ref_doc_id in ref_doc_ids:
            try:
                index.delete_ref_doc(ref_doc_id, delete_from_docstore=True)
            except Exception:
                # Best effort per ref_doc_id so partial state never blocks cleanup
                pass

    def add_pdfs(
        self,
        uploaded_files: Sequence[Tuple[str, bytes]],
        embed_model: BaseEmbedding,
        existing_index: Optional[VectorStoreIndex] = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> Tuple[Optional[VectorStoreIndex], BatchProcessResult]:
        """Validate, chunk, embed, and persist multiple uploaded PDFs.

        Avoids re-embedding already indexed PDFs and updates changed files cleanly.
        """
        self.ensure_directories()
        if not self.records:
            self.load_manifest()

        index = existing_index
        result = BatchProcessResult()
        total = len(uploaded_files)

        for idx, (raw_filename, file_bytes) in enumerate(uploaded_files, start=1):
            safe_name = sanitize_filename(raw_filename)
            if progress_callback:
                progress_callback(idx - 1, total, f"Validating {safe_name}...")

            try:
                processed: ProcessedPDF = validate_and_extract_pdf(
                    filename=safe_name,
                    file_bytes=file_bytes,
                    max_file_size_bytes=self.config.max_file_size_bytes,
                )
            except PDFValidationError as exc:
                result.error_count += 1
                result.outcomes.append(
                    FileProcessOutcome(
                        filename=safe_name,
                        status="error",
                        message=str(exc),
                    )
                )
                continue

            # Exact duplicate check (same SHA-256 content already indexed)
            if processed.doc_hash in self.records:
                result.skipped_count += 1
                result.outcomes.append(
                    FileProcessOutcome(
                        filename=processed.filename,
                        status="skipped_duplicate",
                        message=f"'{processed.filename}' is already in the knowledge base (skipped re-embedding).",
                        page_count=processed.page_count,
                        chunk_count=self.records[processed.doc_hash].chunk_count,
                    )
                )
                continue

            # Same filename with modified content -> remove old version first
            existing_same_name = self._find_by_filename(processed.filename)
            is_update = existing_same_name is not None
            if existing_same_name is not None:
                if index is not None:
                    self._delete_ref_docs_from_index(index, existing_same_name.ref_doc_ids)
                self._delete_managed_pdf(existing_same_name.stored_pdf_name)
                self.records.pop(existing_same_name.doc_hash, None)

            if progress_callback:
                progress_callback(idx - 1, total, f"Chunking & embedding {processed.filename}...")

            nodes = split_documents_into_nodes(
                processed.documents,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            if not nodes:
                result.error_count += 1
                result.outcomes.append(
                    FileProcessOutcome(
                        filename=processed.filename,
                        status="error",
                        message=f"Could not create text chunks from '{processed.filename}'.",
                    )
                )
                continue

            if index is None:
                index = VectorStoreIndex(nodes=nodes, embed_model=embed_model)
            else:
                index.insert_nodes(nodes)

            stored_pdf_name = self._save_managed_pdf(
                processed.doc_hash,
                processed.filename,
                file_bytes,
            )

            self.records[processed.doc_hash] = DocumentRecord(
                doc_hash=processed.doc_hash,
                filename=processed.filename,
                file_size=processed.file_size,
                page_count=processed.page_count,
                extracted_pages=processed.extracted_pages,
                chunk_count=len(nodes),
                ref_doc_ids=list(processed.ref_doc_ids),
                added_at=datetime.now(timezone.utc).isoformat(),
                stored_pdf_name=stored_pdf_name,
                preview_text=processed.preview_text,
            )

            if is_update:
                result.updated_count += 1
                result.outcomes.append(
                    FileProcessOutcome(
                        filename=processed.filename,
                        status="updated",
                        message=(
                            f"Updated '{processed.filename}' "
                            f"({processed.page_count} pages, {len(nodes)} chunks)."
                        ),
                        page_count=processed.page_count,
                        chunk_count=len(nodes),
                    )
                )
            else:
                result.added_count += 1
                result.outcomes.append(
                    FileProcessOutcome(
                        filename=processed.filename,
                        status="added",
                        message=(
                            f"Added '{processed.filename}' "
                            f"({processed.page_count} pages, {len(nodes)} chunks)."
                        ),
                        page_count=processed.page_count,
                        chunk_count=len(nodes),
                    )
                )

            if progress_callback:
                progress_callback(idx, total, f"Finished {processed.filename}")

        if index is not None and (result.added_count > 0 or result.updated_count > 0):
            index.storage_context.persist(persist_dir=str(self.storage_dir))
            self.save_manifest()

        return index, result

    def remove_document(
        self,
        doc_hash: str,
        existing_index: Optional[VectorStoreIndex],
    ) -> Tuple[Optional[VectorStoreIndex], Optional[DocumentRecord]]:
        """Remove a single PDF from both the vector index and persistent storage.

        Ensures no stale chunks or embeddings remain searchable.
        """
        if not self.records:
            self.load_manifest()

        record = self.records.get(doc_hash)
        if record is None:
            return existing_index, None

        index = existing_index
        if index is not None:
            self._delete_ref_docs_from_index(index, record.ref_doc_ids)

        self._delete_managed_pdf(record.stored_pdf_name)
        self.records.pop(doc_hash, None)

        if not self.records or (index is not None and len(index.docstore.docs) == 0):
            self._clear_index_files()
            self.save_manifest()
            return None, record

        if index is not None:
            index.storage_context.persist(persist_dir=str(self.storage_dir))
        self.save_manifest()
        return index, record

    def clear_all(self) -> None:
        """Delete all indexed documents, managed PDFs, and persisted vector files."""
        self.records = {}
        self._clear_index_files()
        if self.manifest_path.exists():
            self.manifest_path.unlink()
        if self.managed_pdfs_dir.exists():
            shutil.rmtree(self.managed_pdfs_dir, ignore_errors=True)
        self.ensure_directories()

    def rebuild_index(
        self,
        embed_model: BaseEmbedding,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> Tuple[Optional[VectorStoreIndex], int]:
        """Rebuild the vector index cleanly from all locally stored PDFs."""
        if not self.records:
            self.load_manifest()

        stored_inputs: List[Tuple[str, bytes]] = []
        for record in list(self.records.values()):
            pdf_path = (
                self.managed_pdfs_dir / record.stored_pdf_name
                if record.stored_pdf_name
                else None
            )
            if pdf_path and pdf_path.exists():
                stored_inputs.append((record.filename, pdf_path.read_bytes()))
            else:
                fallback_path = self.config.data_dir / record.filename
                if fallback_path.exists():
                    stored_inputs.append((record.filename, fallback_path.read_bytes()))

        self._clear_index_files()
        self.records = {}
        self.save_manifest()

        if not stored_inputs:
            return None, 0

        index, batch_result = self.add_pdfs(
            uploaded_files=stored_inputs,
            embed_model=embed_model,
            existing_index=None,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return index, batch_result.added_count

    def get_summary_stats(self) -> Dict[str, int]:
        """Return summary counts for UI display."""
        if not self.records:
            return {"documents": 0, "pages": 0, "chunks": 0, "bytes": 0}
        return {
            "documents": len(self.records),
            "pages": sum(r.page_count for r in self.records.values()),
            "chunks": sum(r.chunk_count for r in self.records.values()),
            "bytes": sum(r.file_size for r in self.records.values()),
        }
