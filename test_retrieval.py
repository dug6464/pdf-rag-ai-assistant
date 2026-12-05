
import os
from pathlib import Path

from dotenv import load_dotenv

from llama_index.core import (
    Settings,
    StorageContext,
    load_index_from_storage
)

from llama_index.embeddings.google_genai import GoogleGenAIEmbedding


# STEP 1: Locate the project folder
PROJECT_DIR = Path(__file__).resolve().parent


# STEP 2: Load the API key from .env
load_dotenv(PROJECT_DIR / ".env")

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("Google API key was not found!")


# STEP 3: Configure Gemini embeddings
Settings.embed_model = GoogleGenAIEmbedding(
    model_name="gemini-embedding-001",
    api_key=api_key
)


# STEP 4: Load the saved vector index
storage_context = StorageContext.from_defaults(
    persist_dir=str(PROJECT_DIR / "storage")
)

index = load_index_from_storage(storage_context)

print("Saved index loaded successfully!")


# STEP 5: Create a retriever
retriever = index.as_retriever(
    similarity_top_k=2
)


# STEP 6: Ask a question
question = "What is a race condition in Java?"

results = retriever.retrieve(question)


# STEP 7: Display the retrieved information
print("\nQUESTION:", question)

print("\nRETRIEVED INFORMATION:")

for i, result in enumerate(results):

    print("\n------------------------------")

    print("RESULT:", i + 1)

    print("------------------------------")

    print(result.node.get_content())

    print("Similarity score:", result.score)


print("\nRetrieval completed successfully!")
