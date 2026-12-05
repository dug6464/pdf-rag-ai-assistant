"""Smoke tests for the Streamlit application entry point (mocked Gemini clients)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from config import AppConfig
from tests.test_document_manager import DeterministicTestEmbedding
from tests.test_rag_engine import RecordingMockLLM

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class TestStreamlitAppSmoke(unittest.TestCase):
    def test_app_shows_clear_error_when_api_key_missing(self) -> None:
        with patch("config.get_google_api_key", return_value=None):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            self.assertEqual(len(at.exception), 0)
            self.assertGreaterEqual(len(at.error), 1)
            error_text = at.error[0].value
            self.assertIn("GOOGLE_API_KEY", error_text)
            self.assertIn(".env", error_text)

    def test_app_starts_cleanly_and_never_exposes_api_key(self) -> None:
        fake_secret = "AIzaSySecretKeyShouldNeverAppearInUI12345"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = AppConfig(
                project_dir=root,
                data_dir=root / "data",
                storage_dir=root / "storage",
                managed_pdfs_dir=root / "storage" / "uploaded_pdfs",
                manifest_path=root / "storage" / "document_manifest.json",
            )
            mock_emb = DeterministicTestEmbedding()
            mock_llm = RecordingMockLLM()

            with patch("config.get_google_api_key", return_value=fake_secret), patch(
                "config.get_config", return_value=cfg
            ), patch(
                "rag_engine.create_gemini_models", return_value=(mock_emb, mock_llm)
            ):
                at = AppTest.from_file(APP_PATH, default_timeout=15).run()
                self.assertEqual(len(at.exception), 0)
                self.assertEqual(len(at.error), 0)
                rendered_text = " ".join(
                    [m.value for m in at.markdown]
                    + [c.value for c in at.caption]
                    + [i.value for i in at.info]
                )
                self.assertIn("PDF AI ASSISTANT", rendered_text)
                self.assertNotIn(fake_secret, rendered_text)


if __name__ == "__main__":
    unittest.main()
