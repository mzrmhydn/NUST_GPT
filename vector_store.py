"""
ChromaDB vector store management.
"""
from pathlib import Path
from langchain_chroma import Chroma

from config import PERSIST_DIR, COLLECTION_NAME, TOP_K
from embeddings import get_embeddings


def create_vector_store(chunks: list) -> Chroma:
    """
    Create a new ChromaDB vector store from document chunks.
    
    Args:
        chunks: List of chunked Document objects
        
    Returns:
        Chroma vector store instance
    """
    embeddings = get_embeddings()
    
    # Remove existing database if present
    persist_path = Path(PERSIST_DIR)
    if persist_path.exists():
        import shutil
        shutil.rmtree(persist_path)
        print(f"✓ Removed existing vector store at {persist_path}")
    
    print("Creating vector store (this may take a moment)...")
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(PERSIST_DIR),
        collection_name=COLLECTION_NAME
    )
    
    print(f"✓ Vector store created with {len(chunks)} documents")
    return vectordb


def load_vector_store() -> Chroma:
    """
    Load an existing ChromaDB vector store.
    
    Returns:
        Chroma vector store instance
        
    Raises:
        FileNotFoundError: If no persisted vector store exists
    """
    persist_path = Path(PERSIST_DIR)
    if not persist_path.exists():
        raise FileNotFoundError(
            f"No vector store found at {persist_path}. "
            "Run with --rebuild to create one."
        )
    
    embeddings = get_embeddings()
    vectordb = Chroma(
        persist_directory=str(PERSIST_DIR),
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )
    
    count = vectordb._collection.count()
    print(f"✓ Loaded vector store with {count} documents")
    return vectordb


def get_retriever(vectordb: Chroma, k: int = TOP_K):
    """
    Get a retriever for similarity search.
    
    Args:
        vectordb: Chroma vector store instance
        k: Number of documents to retrieve
        
    Returns:
        Retriever instance
    """
    return vectordb.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )
