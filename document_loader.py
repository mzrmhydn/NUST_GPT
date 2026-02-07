"""
Document loading and chunking utilities.
"""
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import HANDBOOK_PATH, CHUNK_SIZE, CHUNK_OVERLAP


def load_handbook(path: Path = HANDBOOK_PATH) -> list:
    """
    Load a document (PDF, DOCX, or TXT) and return a list of Document objects.
    
    Args:
        path: Path to the document file
        
    Returns:
        List of Document objects with page_content and metadata
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path.resolve()}")
    
    suffix = path.suffix.lower()
    
    if suffix == ".pdf":
        loader = PyPDFLoader(str(path))
    elif suffix in [".txt", ".md"]:
        loader = TextLoader(str(path), encoding="utf-8")
    elif suffix == ".docx":
        loader = Docx2txtLoader(str(path))
    else:
        raise ValueError(f"Unsupported file type: {suffix}. Use PDF, TXT, MD, or DOCX.")
    
    docs = loader.load()
    print(f"✓ Loaded {len(docs)} pages from {path.name}")
    return docs


def create_chunks(documents: list) -> list:
    """
    Split documents into smaller chunks for embedding.
    
    Args:
        documents: List of Document objects
        
    Returns:
        List of chunked Document objects
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunks = splitter.split_documents(documents)
    print(f"✓ Created {len(chunks)} chunks")
    return chunks
