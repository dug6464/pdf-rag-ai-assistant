"""Centralized configuration, environment loading, and safe error formatting."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Project directories
PROJECT_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = PROJECT_DIR / "data"
STORAGE_DIR: Path = PROJECT_DIR / "storage"
MANAGED_PDFS_DIR: Path = STORAGE_DIR / "uploaded_pdfs"
MANIFEST_PATH: Path = STORAGE_DIR / "document_manifest.json"
ENV_PATH: Path = PROJECT_DIR / ".env"

# Model configuration (defaults match the existing project stack)
DEFAULT_EMBEDDING_MODEL: str = "gemini-embedding-001"
DEFAULT_LLM_MODEL: str = "gemini-3.5-flash-lite"

# Chunking and retrieval configuration
DEFAULT_CHUNK_SIZE: int = 512
DEFAULT_CHUNK_OVERLAP: int = 64
DEFAULT_SIMILARITY_TOP_K: int = 4
DEFAULT_CITATION_CHUNK_SIZE: int = 512
DEFAULT_CITATION_CHUNK_OVERLAP: int = 50
MAX_HISTORY_TURNS_FOR_CONTEXT: int = 6

# Upload safety limits
MAX_FILE_SIZE_MB: int = 50
MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024
ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".pdf"})


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime configuration for the PDF AI Assistant."""

    project_dir: Path = PROJECT_DIR
    data_dir: Path = DATA_DIR
    storage_dir: Path = STORAGE_DIR
    managed_pdfs_dir: Path = MANAGED_PDFS_DIR
    manifest_path: Path = MANIFEST_PATH
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    llm_model: str = DEFAULT_LLM_MODEL
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    similarity_top_k: int = DEFAULT_SIMILARITY_TOP_K
    citation_chunk_size: int = DEFAULT_CITATION_CHUNK_SIZE
    citation_chunk_overlap: int = DEFAULT_CITATION_CHUNK_OVERLAP
    max_file_size_bytes: int = MAX_FILE_SIZE_BYTES


def get_config() -> AppConfig:
    """Return runtime configuration, allowing optional model env overrides."""
    load_dotenv(ENV_PATH, override=False)
    embedding_model = os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
    llm_model = os.getenv("GEMINI_LLM_MODEL", DEFAULT_LLM_MODEL).strip()
    return AppConfig(
        embedding_model=embedding_model or DEFAULT_EMBEDDING_MODEL,
        llm_model=llm_model or DEFAULT_LLM_MODEL,
    )


def get_google_api_key() -> Optional[str]:
    """Safely load GOOGLE_API_KEY from .env/environment or Streamlit secrets.

    Returns None if not configured. Never logs or raises the key value.
    """
    load_dotenv(ENV_PATH, override=False)
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if api_key and api_key != "your_google_api_key_here":
        return api_key

    # Fallback for Streamlit Community Cloud secrets
    try:
        import streamlit as st

        secret_key = st.secrets.get("GOOGLE_API_KEY", "")
        if isinstance(secret_key, str) and secret_key.strip():
            return secret_key.strip()
    except Exception:
        # st.secrets is unavailable outside Streamlit or when secrets.toml is absent
        pass

    return None


def redact_secrets(text: str) -> str:
    """Remove potential Google API keys or bearer tokens from error messages."""
    if not text:
        return ""
    # Redact standard Google API key prefixes (AIza...) and generic key= patterns
    cleaned = re.sub(r"AIza[0-9A-Za-z\-_]{10,}", "[REDACTED_API_KEY]", text)
    cleaned = re.sub(
        r"(?i)(api[_-]?key\s*[=:]\s*)['\"]?[0-9A-Za-z\-_]{10,}['\"]?",
        r"\1[REDACTED]",
        cleaned,
    )
    return cleaned


def format_user_friendly_error(exc: Exception, context: str = "") -> str:
    """Translate low-level exceptions into clear, secret-safe user messages."""
    raw = redact_secrets(str(exc))
    lower = raw.lower()
    prefix = f"{context}: " if context else ""

    if "429" in lower or "resource_exhausted" in lower or "quota" in lower or "rate limit" in lower:
        return (
            f"{prefix}Gemini API quota or rate limit exceeded (HTTP 429). "
            "Please wait a short moment before trying again, or verify your Gemini API quota."
        )

    if (
        "api_key_invalid" in lower
        or "invalid api key" in lower
        or "401" in lower
        or "403" in lower
        or "permission_denied" in lower
        or "unauthenticated" in lower
    ):
        return (
            f"{prefix}Google API key appears invalid or unauthorized. "
            "Please check GOOGLE_API_KEY in your .env file (or Streamlit Secrets)."
        )

    if any(
        token in lower
        for token in (
            "connection",
            "timeout",
            "timed out",
            "network",
            "dns",
            "name resolution",
            "ssl",
            "unreachable",
            "remotedisconnected",
        )
    ):
        return (
            f"{prefix}Network error while contacting the Gemini API. "
            "Please check your internet connection and try again."
        )

    if "modulenotfounderror" in lower or "no module named" in lower:
        return (
            f"{prefix}A required Python dependency is missing ({raw}). "
            "Run `pip install -r requirements.txt` and restart the app."
        )

    if raw:
        return f"{prefix}{raw}"
    return f"{prefix}An unexpected error occurred ({type(exc).__name__})."
