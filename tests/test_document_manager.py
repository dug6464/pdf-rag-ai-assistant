"""Tests for persistent document management, deduplication, removal, and recovery."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from typing import List

from llama_index.core.base.embeddings.base import BaseEmbedding

from config import AppConfig
from document_manager import DocumentManager
from tests.test_pdf_processor import _build_text_pdf_bytes


class DeterministicTestEmbedding(BaseEmbedding):
    """Lightweight deterministic embedding model for offline tests (no API calls)."""

    embed_dim: int = 8

    def _encode(self, text: str) -> List[float]:
        lower = text.lower()
        # Give distinct topic dimensions so retrieval prefers matching topics
        vec = [
            1.0 if "thread" in lower or "java" in lower else 0.0,
            1.0 if "database" in lower or "sql" in lower else 0.0,
            1.0 if "python" in lower or "streamlit" in lower else 0.0,
            1.0 if "citation" in lower or "source" in lower else 0.0,
            0.1,
            0.1,
            0.1,
            0.1,
        ]
        digest = hashlib.md5(lower.encode("utf-8")).digest()
        vec[4] = digest[0] / 255.0 * 0.05
        return vec

    def _get_query_embedding(self, query: str) -> List[float]:
        return self._encode(query)

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._encode(query)

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._encode(text)

    async def _aget_text_embedding(self, text: str) -> List[float]:
        return self._encode(text)


class TestDocumentManager(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.config = AppConfig(
            project_dir=self.root,
            data_dir=self.root / "data",
            storage_dir=self.root / "storage",
            managed_pdfs_dir=self.root / "storage" / "uploaded_pdfs",
            manifest_path=self.root / "storage" / "document_manifest.json",
        )
        self.embed_model = DeterministicTestEmbedding()
        self.manager = DocumentManager(config=self.config)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_add_persist_reload_and_deduplicate_pdfs(self) -> None:
        pdf_a = _build_text_pdf_bytes(["Java multithreading improves responsiveness."])
        pdf_b = _build_text_pdf_bytes(["SQL database indexing speeds up queries."])

        index, result = self.manager.add_pdfs(
            uploaded_files=[("java.pdf", pdf_a), ("sql.pdf", pdf_b)],
            embed_model=self.embed_model,
        )
        self.assertIsNotNone(index)
        self.assertEqual(result.added_count, 2)
        self.assertEqual(len(self.manager.records), 2)
        self.assertTrue(self.config.manifest_path.exists())
        self.assertTrue(self.manager.has_persisted_index_files())

        # Re-uploading exact duplicate should be skipped without re-embedding
        index, dup_result = self.manager.add_pdfs(
            uploaded_files=[("java.pdf", pdf_a)],
            embed_model=self.embed_model,
            existing_index=index,
        )
        self.assertEqual(dup_result.added_count, 0)
        self.assertEqual(dup_result.skipped_count, 1)
        self.assertEqual(dup_result.outcomes[0].status, "skipped_duplicate")

        # Reloading from disk in a fresh DocumentManager preserves both PDFs
        fresh_manager = DocumentManager(config=self.config)
        reloaded_index, reloaded_records, warning = fresh_manager.load_knowledge_base(
            self.embed_model
        )
        self.assertIsNone(warning)
        self.assertIsNotNone(reloaded_index)
        self.assertEqual(len(reloaded_records), 2)

        retriever = reloaded_index.as_retriever(similarity_top_k=2)
        hits = retriever.retrieve("SQL database indexing")
        filenames = {hit.node.metadata["file_name"] for hit in hits}
        self.assertIn("sql.pdf", filenames)

    def test_remove_document_eliminates_stale_embeddings(self) -> None:
        pdf_a = _build_text_pdf_bytes(["Java multithreading improves responsiveness."])
        pdf_b = _build_text_pdf_bytes(["SQL database indexing speeds up queries."])

        index, _ = self.manager.add_pdfs(
            uploaded_files=[("java.pdf", pdf_a), ("sql.pdf", pdf_b)],
            embed_model=self.embed_model,
        )
        sql_hash = next(
            h for h, rec in self.manager.records.items() if rec.filename == "sql.pdf"
        )

        updated_index, removed = self.manager.remove_document(sql_hash, index)
        self.assertIsNotNone(removed)
        self.assertEqual(removed.filename, "sql.pdf")
        self.assertIsNotNone(updated_index)
        self.assertEqual(len(self.manager.records), 1)

        # Reload from persisted storage to prove removal persisted and no stale vectors remain
        fresh_manager = DocumentManager(config=self.config)
        reloaded_index, reloaded_records, warning = fresh_manager.load_knowledge_base(
            self.embed_model
        )
        self.assertIsNone(warning)
        self.assertEqual(len(reloaded_records), 1)

        retriever = reloaded_index.as_retriever(similarity_top_k=5)
        hits = retriever.retrieve("SQL database indexing")
        retrieved_files = [hit.node.metadata["file_name"] for hit in hits]
        retrieved_texts = " ".join(hit.node.get_content() for hit in hits)

        self.assertNotIn("sql.pdf", retrieved_files)
        self.assertNotIn("SQL database", retrieved_texts)
        self.assertIn("java.pdf", retrieved_files)

    def test_removing_last_document_cleans_index_files(self) -> None:
        pdf_a = _build_text_pdf_bytes(["Only document in store."])
        index, _ = self.manager.add_pdfs([("only.pdf", pdf_a)], self.embed_model)
        only_hash = next(iter(self.manager.records))

        new_index, removed = self.manager.remove_document(only_hash, index)
        self.assertIsNone(new_index)
        self.assertIsNotNone(removed)
        self.assertEqual(len(self.manager.records), 0)
        self.assertFalse(self.manager.has_persisted_index_files())

    def test_rebuild_index_and_corrupted_storage_recovery(self) -> None:
        pdf_a = _build_text_pdf_bytes(["Python Streamlit RAG assistant."])
        self.manager.add_pdfs([("rag.pdf", pdf_a)], self.embed_model)

        # Corrupt docstore.json
        (self.config.storage_dir / "docstore.json").write_text("{broken json", encoding="utf-8")

        fresh_manager = DocumentManager(config=self.config)
        loaded_index, records, warning = fresh_manager.load_knowledge_base(self.embed_model)
        self.assertIsNone(loaded_index)
        self.assertEqual(len(records), 1)
        self.assertIsNotNone(warning)
        self.assertIn("corrupted", warning.lower())

        # Rebuild recovers cleanly from saved PDF copy
        rebuilt_index, count = fresh_manager.rebuild_index(self.embed_model)
        self.assertIsNotNone(rebuilt_index)
        self.assertEqual(count, 1)
        self.assertTrue(fresh_manager.has_persisted_index_files())

    def test_clear_all_resets_everything(self) -> None:
        pdf_a = _build_text_pdf_bytes(["Temporary content."])
        self.manager.add_pdfs([("temp.pdf", pdf_a)], self.embed_model)
        self.manager.clear_all()

        self.assertEqual(len(self.manager.records), 0)
        self.assertFalse(self.manager.has_persisted_index_files())
        self.assertFalse(self.config.manifest_path.exists())


if __name__ == "__main__":
    unittest.main()
