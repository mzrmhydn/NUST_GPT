"""
Configuration settings for the NUST Handbook RAG System.
"""
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent
HANDBOOK_PATH = BASE_DIR / "Revised-Undergraduate-Handbook.pdf"
PERSIST_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "nust_handbook"

# Embedding Model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# LLM Settings
LLM_MODEL = "llama3.1:8b"
LLM_TEMPERATURE = 0.2

# Chunking Settings
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150

# Retrieval Settings
TOP_K = 5
