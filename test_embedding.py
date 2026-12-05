
import os

from dotenv import load_dotenv
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

# Load the API key from .env
load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("Google API key was not found!")

# Create the Gemini embedding model
embed_model = GoogleGenAIEmbedding(
    model_name="gemini-embedding-001",
    api_key=api_key
)

# Convert a sentence into a numerical vector
text = "A race condition happens when multiple threads access shared data."

embedding = embed_model.get_text_embedding(text)

print("Embedding created successfully!")
print("Vector length:", len(embedding))
print("First 10 numbers:", embedding[:10])
