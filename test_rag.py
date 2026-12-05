
import os
from pathlib import Path

from dotenv import load_dotenv

from llama_index.core import (
    Settings,
    StorageContext,
    load_index_from_storage
)

from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI


# STEP 1: Locate project folder
PROJECT_DIR = Path(__file__).resolve().parent


# STEP 2: Load API key
load_dotenv(PROJECT_DIR / ".env")

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("Google API key was not found!")


# STEP 3: Configure Gemini embeddings
Settings.embed_model = GoogleGenAIEmbedding(
    model_name="gemini-embedding-001",
    api_key=api_key
)


# STEP 4: Configure Gemini language model
Settings.llm = GoogleGenAI(
    model="gemini-3.5-flash-lite",
    api_key=api_key
)


# STEP 5: Load saved vector index
storage_context = StorageContext.from_defaults(
    persist_dir=str(PROJECT_DIR / "storage")
)

index = load_index_from_storage(storage_context)

print("Vector index loaded successfully!")


# STEP 6: Create query engine
query_engine = index.as_query_engine(
    similarity_top_k=2
)


# STEP 7: Ask a question
question = "What is a race condition in Java?"

print("\nQUESTION:", question)


# STEP 8: Generate answer using Gemini
response = query_engine.query(question)

print("\nGEMINI ANSWER:")
print(response)


# STEP 9: Display source chunks
print("\nSOURCE INFORMATION:")

for i, source in enumerate(response.source_nodes):

    print("\nSOURCE:", i + 1)

    print(source.node.get_content())

    print("Similarity score:", source.score)


print("\nRAG application completed successfully!")
