# NUST Handbook RAG System

A Retrieval-Augmented Generation (RAG) system for answering student queries based on the NUST undergraduate handbook. Built with LangChain, ChromaDB, and Ollama.

## Features

- 📄 **PDF Processing**: Automatically loads and chunks the handbook PDF
- 🔍 **Semantic Search**: Uses ChromaDB vector store with HuggingFace embeddings
- 🤖 **Local LLM**: Runs entirely locally using Ollama (llama3.1:8b)
- 💬 **Interactive CLI**: Ask questions in interactive mode or via command line
- 📚 **Source Citations**: Provides page numbers for all answers

## Prerequisites

- Python 3.11+
- [Ollama](https://ollama.ai/) installed with `llama3.1:8b` model

```bash
# Install Ollama and pull the model
ollama pull llama3.1:8b
```

## Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/NUST_GPT.git
cd NUST_GPT

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Build the Vector Index (First Time)

```bash
python main.py --rebuild
```

### Interactive Mode

```bash
python main.py
```

### Single Query

```bash
python main.py --query "What is the attendance policy?"
```

## Project Structure

```
NUST_GPT/
├── main.py              # CLI interface
├── config.py            # Configuration settings
├── document_loader.py   # PDF loading & chunking
├── embeddings.py        # HuggingFace embeddings
├── vector_store.py      # ChromaDB management
├── rag_chain.py         # RAG logic & LLM integration
├── requirements.txt     # Python dependencies
└── Revised-Undergraduate-Handbook.pdf
```

## Configuration

Edit `config.py` to customize:

- `HANDBOOK_PATH`: Path to your handbook PDF
- `LLM_MODEL`: Ollama model to use (default: `llama3.1:8b`)
- `CHUNK_SIZE`: Text chunk size for embeddings
- `TOP_K`: Number of documents to retrieve

## License

MIT License
