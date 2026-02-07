"""
Embedding model setup.
"""
from langchain_huggingface import HuggingFaceEmbeddings

from config import EMBEDDING_MODEL


def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Initialize and return the HuggingFace embedding model.
    
    Returns:
        HuggingFaceEmbeddings instance
    """
    print(f"Loading embedding model: {EMBEDDING_MODEL}...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    print("✓ Embedding model ready")
    return embeddings
