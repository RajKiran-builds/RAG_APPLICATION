
import os
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Groq API key
GROQ_API_KEY = os.getenv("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")

# Groq model
GROQ_MODEL = "openai/gpt-oss-120b"

# Embedding model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Chunking configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Number of chunks to retrieve
TOP_K = 4
