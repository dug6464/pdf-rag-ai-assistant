"""Tests for configuration loading, secret redaction, and user-friendly errors."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from config import format_user_friendly_error, get_google_api_key, redact_secrets


class TestConfigAndErrors(unittest.TestCase):
    def test_redact_secrets_masks_google_api_keys(self) -> None:
        raw = "Request failed for key AIzaSyDummyTestKey1234567890 and api_key=secret_token_987654"
        cleaned = redact_secrets(raw)
        self.assertNotIn("AIzaSyDummyTestKey1234567890", cleaned)
        self.assertNotIn("secret_token_987654", cleaned)
        self.assertIn("[REDACTED_API_KEY]", cleaned)

    def test_format_error_handles_quota_429(self) -> None:
        msg = format_user_friendly_error(
            RuntimeError("429 RESOURCE_EXHAUSTED: Quota exceeded"),
            context="Chat failed",
        )
        self.assertIn("429", msg)
        self.assertIn("quota", msg.lower())
        self.assertTrue(msg.startswith("Chat failed:"))

    def test_format_error_handles_invalid_api_key_without_leaking_secret(self) -> None:
        msg = format_user_friendly_error(
            RuntimeError("401 API_KEY_INVALID for AIzaSyFakeKey123456789012")
        )
        self.assertIn("invalid or unauthorized", msg.lower())
        self.assertNotIn("AIzaSyFakeKey123456789012", msg)

    def test_format_error_handles_network_errors(self) -> None:
        msg = format_user_friendly_error(ConnectionError("Connection timed out"))
        self.assertIn("network error", msg.lower())

    def test_get_google_api_key_ignores_placeholder(self) -> None:
        with patch("config.load_dotenv"), patch.dict(
            os.environ, {"GOOGLE_API_KEY": "your_google_api_key_here"}, clear=True
        ):
            self.assertIsNone(get_google_api_key())

    def test_get_google_api_key_reads_env(self) -> None:
        with patch("config.load_dotenv"), patch.dict(
            os.environ, {"GOOGLE_API_KEY": "valid-test-key-value"}, clear=True
        ):
            self.assertEqual(get_google_api_key(), "valid-test-key-value")


if __name__ == "__main__":
    unittest.main()
