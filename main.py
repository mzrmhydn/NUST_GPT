"""
NUST Handbook RAG System - Main CLI Interface

A Retrieval-Augmented Generation system for answering student queries
based on the NUST undergraduate handbook.

Usage:
    python main.py              # Interactive query mode
    python main.py --rebuild    # Rebuild the vector index
    python main.py --query "your question here"  # Single query mode
"""
import argparse
import sys

from config import HANDBOOK_PATH


def rebuild_index():
    """Rebuild the vector store from the handbook PDF."""
    from document_loader import load_handbook, create_chunks
    from vector_store import create_vector_store
    
    print("\n" + "="*50)
    print("REBUILDING VECTOR INDEX")
    print("="*50 + "\n")
    
    # Load and chunk documents
    docs = load_handbook(HANDBOOK_PATH)
    chunks = create_chunks(docs)
    
    # Create vector store
    vectordb = create_vector_store(chunks)
    
    print("\n✓ Index rebuilt successfully!")
    return vectordb


def print_result(result: dict):
    """Pretty print the RAG result."""
    print("\n" + "="*50)
    print("ANSWER")
    print("="*50)
    print(result["answer"])
    
    if result["sources"]:
        print("\n" + "-"*50)
        print("SOURCES")
        print("-"*50)
        seen_pages = set()
        for src in result["sources"]:
            if src["page"] and src["page"] not in seen_pages:
                print(f"  • Page {src['page']}")
                seen_pages.add(src["page"])


def interactive_mode(vectordb):
    """Run interactive query loop."""
    from rag_chain import rag_answer
    
    print("\n" + "="*50)
    print("NUST HANDBOOK ASSISTANT")
    print("="*50)
    print("Ask questions about the NUST undergraduate handbook.")
    print("Type 'quit' or 'exit' to stop.\n")
    
    while True:
        try:
            question = input("Your question: ").strip()
            
            if not question:
                continue
            
            if question.lower() in ["quit", "exit", "q"]:
                print("\nGoodbye!")
                break
            
            print("\nSearching handbook...")
            result = rag_answer(vectordb, question)
            print_result(result)
            print()
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break


def single_query(vectordb, question: str):
    """Answer a single query and exit."""
    from rag_chain import rag_answer
    
    print(f"\nQuestion: {question}")
    print("Searching handbook...")
    
    result = rag_answer(vectordb, question)
    print_result(result)


def main():
    parser = argparse.ArgumentParser(
        description="NUST Handbook RAG System - Answer student queries using the handbook"
    )
    parser.add_argument(
        "--rebuild", 
        action="store_true",
        help="Rebuild the vector index from the handbook PDF"
    )
    parser.add_argument(
        "--query", "-q",
        type=str,
        help="Ask a single question and exit"
    )
    
    args = parser.parse_args()
    
    # Handle rebuild
    if args.rebuild:
        vectordb = rebuild_index()
        if not args.query:
            return
    else:
        # Load existing vector store
        from vector_store import load_vector_store
        try:
            vectordb = load_vector_store()
        except FileNotFoundError as e:
            print(f"\n❌ Error: {e}")
            print("Run: python main.py --rebuild")
            sys.exit(1)
    
    # Handle query modes
    if args.query:
        single_query(vectordb, args.query)
    else:
        interactive_mode(vectordb)


if __name__ == "__main__":
    main()
