"""Tests for RAG answering, numbered citations, and follow-up question rewriting."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any, List, Sequence

from llama_index.core.base.llms.types import CompletionResponse, LLMMetadata
from llama_index.core.llms import CustomLLM

from config import AppConfig
from document_manager import DocumentManager
from rag_engine import (
    answer_question,
    build_suggested_questions,
    extract_cited_numbers,
    rewrite_followup_question,
)
from tests.test_document_manager import DeterministicTestEmbedding
from tests.test_pdf_processor import _build_text_pdf_bytes


class RecordingMockLLM(CustomLLM):
    """Deterministic mock LLM that records prompts and produces citation answers."""

    recorded_prompts: List[str] = []

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(context_window=4096, num_output=256, model_name="mock-gemini")

    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        self.recorded_prompts.append(prompt)
        if "Standalone question:" in prompt:
            return CompletionResponse(
                text="What are the advantages of Java multithreading?"
            )
        return CompletionResponse(
            text=(
                "The main advantage of multithreading is improved responsiveness [1], "
                "and multiple documents can be searched together [2]."
            )
        )

    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any):
        yield self.complete(prompt, formatted=formatted, **kwargs)


class TestRAGEngine(unittest.TestCase):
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
        self.llm = RecordingMockLLM()
        self.llm.recorded_prompts = []

        pdf_1 = _build_text_pdf_bytes(
            ["Java multithreading improves responsiveness and processor utilization."]
        )
        pdf_2 = _build_text_pdf_bytes(
            ["Citation grounding verifies every claim against the original PDF page."]
        )
        self.index, _ = self.manager.add_pdfs(
            [("threads.pdf", pdf_1), ("citations.pdf", pdf_2)],
            self.embed_model,
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_first_turn_skips_condense_and_returns_matching_citations(self) -> None:
        rag_response = answer_question(
            index=self.index,
            llm=self.llm,
            question="What is the advantage of multithreading?",
            chat_history=[],
            similarity_top_k=2,
        )
        self.assertIn("[1]", rag_response.answer)
        self.assertEqual(
            rag_response.standalone_question,
            "What is the advantage of multithreading?",
        )
        # Only QA call happened, no unnecessary condense call
        self.assertEqual(len(self.llm.recorded_prompts), 1)
        self.assertGreaterEqual(len(rag_response.sources), 2)

        first_source = rag_response.sources[0]
        self.assertEqual(first_source.source_number, 1)
        self.assertTrue(first_source.cited_in_answer)
        self.assertIn(first_source.filename, {"threads.pdf", "citations.pdf"})
        self.assertEqual(first_source.page, "1")
        self.assertIsNotNone(first_source.score)
        self.assertFalse(first_source.content.startswith("Source 1:"))

    def test_followup_question_rewrites_with_chat_history(self) -> None:
        history = [
            {"role": "user", "content": "What is Java multithreading?"},
            {"role": "assistant", "content": "Multithreading runs multiple threads concurrently [1]."},
        ]
        rag_response = answer_question(
            index=self.index,
            llm=self.llm,
            question="What are its advantages?",
            chat_history=history,
            similarity_top_k=2,
        )
        self.assertEqual(
            rag_response.standalone_question,
            "What are the advantages of Java multithreading?",
        )
        # One condense call + one QA call
        self.assertGreaterEqual(len(self.llm.recorded_prompts), 2)
        self.assertIn("What is Java multithreading?", self.llm.recorded_prompts[0])

    def test_rewrite_followup_returns_original_when_history_empty(self) -> None:
        result = rewrite_followup_question(self.llm, "Explain threads", [])
        self.assertEqual(result, "Explain threads")
        self.assertEqual(len(self.llm.recorded_prompts), 0)

    def test_extract_cited_numbers_handles_variants(self) -> None:
        self.assertEqual(extract_cited_numbers("See [1] and [2, 4]."), {1, 2, 4})
        self.assertEqual(extract_cited_numbers("No citations here."), set())

    def test_suggested_questions_adapt_to_document_count(self) -> None:
        self.assertEqual(build_suggested_questions([]), [])
        single = build_suggested_questions(["java_multithreading_sample.pdf"])
        self.assertTrue(any("java_multithreading_sample.pdf" in q for q in single))
        multi = build_suggested_questions(["a.pdf", "b.pdf"])
        self.assertTrue(any("a.pdf" in q and "b.pdf" in q for q in multi))


if __name__ == "__main__":
    unittest.main()
