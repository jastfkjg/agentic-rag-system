# Simple RAG Project with LangChain

A simple Retrieval-Augmented Generation (RAG) system built with Python and LangChain. This is an initial implementation that can be extended with vector databases (Milvus, etc.) and additional tools.

## Features

- Document loading (PDF, TXT, MD)
- Text chunking and embedding
- Vector storage using ChromaDB (easily replaceable with Milvus)
- Question-answering with source retrieval
- Simple and extensible architecture

## Project Structure

```
ragV0/
├── src/
│   └── rag_system.py      # Main RAG system implementation
├── documents/              # Place your documents here
├── example.py             # Example usage script
├── requirements.txt       # Python dependencies
├── .env.example          # Environment variables template
└── README.md             # This file
```

## Setup

1. **Clone or navigate to the project directory**

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables:**
   ```bash
   cp .env.example .env
   ```
   Then edit `.env` and add your API key:
   ```
   # For DeepSeek (default)
   DEEPSEEK_API_KEY=your_deepseek_api_key_here
   
   # Or for OpenAI
   # OPENAI_API_KEY=your_openai_api_key_here
   ```

## Usage

### Basic Usage

```python
from src.rag_system import SimpleRAG

# Initialize the RAG system with DeepSeek (default)
rag = SimpleRAG(
    provider="deepseek"  # Use "openai" for OpenAI models
)

# Load documents
rag.load_from_files([
    "documents/document1.pdf",
    "documents/document2.txt"
])

# Query the system
result = rag.query("What is the main topic?")
print(result['result'])
```

### Run the Example

```bash
python example.py
```

## Configuration

The `SimpleRAG` class can be configured with:

- `embedding_model`: Embedding model name (default: "deepseek-embedding" for DeepSeek, "text-embedding-3-small" for OpenAI)
- `llm_model`: LLM model name (default: "deepseek-chat" for DeepSeek, "gpt-3.5-turbo" for OpenAI)
- `provider`: Provider to use - "deepseek" or "openai" (default: "deepseek")
- `persist_directory`: Directory to persist vector store (None for in-memory)
- `api_key`: API key (optional, will use environment variable if not provided)
- `base_url`: Base URL for API (optional, uses default based on provider)

Example with DeepSeek:
```python
rag = SimpleRAG(
    embedding_model="deepseek-embedding",
    llm_model="deepseek-chat",
    provider="deepseek",
    persist_directory="./vector_db"
)
```

Example with OpenAI:
```python
rag = SimpleRAG(
    embedding_model="text-embedding-3-large",
    llm_model="gpt-4",
    provider="openai",
    persist_directory="./vector_db"
)
```

## Future Enhancements

This project is designed to be extended with:

- **Vector Databases**: Replace ChromaDB with Milvus, Pinecone, or Weaviate
- **Additional Tools**: Add web search, calculator, code execution, etc.
- **Advanced Retrieval**: Implement hybrid search, re-ranking, etc.
- **Multi-modal Support**: Add support for images, audio, etc.
- **Agent Framework**: Integrate with LangChain agents for tool use

## Dependencies

- `langchain`: Core LangChain framework
- `langchain-community`: Community integrations
- `langchain-openai`: OpenAI integrations
- `chromadb`: Vector database (can be replaced)
- `python-dotenv`: Environment variable management
- `pypdf`: PDF document loading
- `faiss-cpu`: Alternative vector store option

## Notes

- **DeepSeek is the default provider** - Make sure you have a valid `DEEPSEEK_API_KEY` in your `.env` file
- You can also use OpenAI by setting `provider="openai"` and providing `OPENAI_API_KEY`
- The current implementation uses ChromaDB for simplicity, but the architecture allows easy replacement with other vector databases
- Documents are automatically chunked with overlap for better context preservation
- DeepSeek API is OpenAI-compatible, so it works seamlessly with LangChain's OpenAI integrations

## License

This is a starter project for educational purposes.

