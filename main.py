
import os
from pathlib import Path

from dotenv import load_dotenv

from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    Settings
)

from llama_index.embeddings.google_genai import GoogleGenAIEmbedding


# STEP 1: Load API key
PROJECT_DIR = Path(__file__).resolve().parent

load_dotenv(PROJECT_DIR / ".env")

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("Google API key was not found!")


# STEP 2: Configure Gemini embeddings
Settings.embed_model = GoogleGenAIEmbedding(
    model_name="gemini-embedding-001",
    api_key=api_key
)


# STEP 3: Load PDF documents
DATA_DIR = PROJECT_DIR / "data"

documents = SimpleDirectoryReader(
    input_dir=str(DATA_DIR)
).load_data()

print("Documents loaded:", len(documents))


# STEP 4: Create vector index
index = VectorStoreIndex.from_documents(documents)

print("Vector index created successfully!")


# STEP 5: Save the index locally
index.storage_context.persist(
    persist_dir=str(PROJECT_DIR / "storage")
)

print("Index saved successfully!")
