"""
RAG chain logic and LLM integration.
"""
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

from config import LLM_MODEL, LLM_TEMPERATURE, TOP_K


def get_llm() -> ChatOllama:
    """
    Initialize the Ollama LLM.
    
    Returns:
        ChatOllama instance
    """
    return ChatOllama(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE
    )


# System prompt for the RAG assistant
RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", 
     "You are a helpful NUST university assistant for students. "
     "Answer ONLY using the provided handbook context. "
     "If the answer is not in the context, say you don't know and suggest "
     "the student contact their department or registrar office. "
     "Be clear, concise, and helpful. "
     "Include page citations when available."),
    ("human",
     "Question: {question}\n\n"
     "Handbook Context:\n{context}\n\n"
     "Provide a helpful answer for the student:")
])


def format_context(docs: list) -> str:
    """
    Format retrieved documents into a context string.
    
    Args:
        docs: List of retrieved Document objects
        
    Returns:
        Formatted context string with source citations
    """
    lines = []
    for i, doc in enumerate(docs, 1):
        meta = doc.metadata or {}
        page = meta.get("page")
        source = meta.get("source", "handbook")
        
        # Create citation tag
        tag = f"[{i}]"
        if page is not None:
            tag += f" (Page {page + 1})"  # Pages are 0-indexed
        
        lines.append(f"{tag}\n{doc.page_content}")
    
    return "\n\n---\n\n".join(lines)


def get_sources(docs: list) -> list:
    """
    Extract source information from retrieved documents.
    
    Args:
        docs: List of retrieved Document objects
        
    Returns:
        List of source dictionaries
    """
    sources = []
    for doc in docs:
        meta = doc.metadata or {}
        page = meta.get("page")
        sources.append({
            "source": meta.get("source", "handbook"),
            "page": page + 1 if page is not None else None  # Convert to 1-indexed
        })
    return sources


def rag_answer(vectordb, question: str, k: int = TOP_K) -> dict:
    """
    Answer a question using RAG (Retrieve-Augment-Generate).
    
    Args:
        vectordb: ChromaDB vector store
        question: User's question
        k: Number of documents to retrieve
        
    Returns:
        Dictionary containing answer, sources, and retrieved docs
    """
    # Retrieve relevant documents
    docs = vectordb.similarity_search(question, k=k)
    
    if not docs:
        return {
            "answer": "I couldn't find anything relevant in the student handbook. "
                     "Please contact your department or the registrar's office.",
            "sources": [],
            "retrieved_docs": []
        }
    
    # Format context and create prompt
    context = format_context(docs)
    prompt = RAG_PROMPT.format_messages(question=question, context=context)
    
    # Generate answer using LLM
    llm = get_llm()
    response = llm.invoke(prompt)
    
    return {
        "answer": response.content,
        "sources": get_sources(docs),
        "retrieved_docs": docs
    }
