# RAG Chat Bot

A Retrieval-Augmented Generation (RAG) chatbot that ingests domain-specific documents, generates semantic embeddings, and retrieves relevant chunks to ground GPT-4 responses with source citations.

## Features

- **Multi-Format Document Ingestion**: Support for PDF, TXT, Markdown, and DOCX files
- **Hybrid Search**: Combines BM25 keyword search with vector similarity using Reciprocal Rank Fusion (RRF)
- **Semantic Embeddings**: Uses SentenceTransformers (all-MiniLM-L6-v2) for document embeddings
- **Vector Database**: Qdrant for efficient similarity search with Docker support
- **Source Citations**: Every response includes references to source documents with relevance scores
- **Chat History**: Maintains conversation context for follow-up questions
- **Modern UI**: Clean Streamlit interface with light theme

## Architecture

```
Documents (PDF/TXT/MD/DOCX)
         |
         v
  Document Processor (chunking)
         |
         v
  SentenceTransformers (embeddings)
         |
         v
  Qdrant Vector DB + BM25 Index
         |
         v
  Hybrid Search (RRF fusion)
         |
         v
  GPT-4 (response generation)
         |
         v
  Streamlit UI (chat interface)
```

## Tech Stack

| Component | Technology |
|-----------|------------|
| Embeddings | SentenceTransformers (all-MiniLM-L6-v2) |
| Vector DB | Qdrant |
| Sparse Search | BM25 (rank-bm25) |
| LLM | OpenAI GPT-4 |
| UI | Streamlit |
| Document Parsing | pypdf, python-docx |

## Installation

### Prerequisites

- Python 3.9+
- Docker (for Qdrant)
- OpenAI API key

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/Nithinreddyyarradla/RAG-chatbot.git
   cd RAG-chatbot
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**
   ```bash
   cp .env.example .env
   # Edit .env and add your OPENAI_API_KEY
   ```

4. **Start Qdrant**
   ```bash
   docker compose up -d
   ```

5. **Run the application**
   ```bash
   streamlit run app.py
   ```

6. Open http://localhost:8501 in your browser

## Usage

1. **Upload Documents**: Use the sidebar to upload PDF, TXT, MD, or DOCX files
2. **Process Documents**: Click "Process Documents" to ingest and index the files
3. **Ask Questions**: Type your questions in the chat input
4. **View Sources**: Expand the "Sources" section to see which document chunks informed the response

## Configuration

Key settings in `.env`:

| Variable | Description | Default |
|----------|-------------|---------|
| OPENAI_API_KEY | Your OpenAI API key | - |
| QDRANT_HOST | Qdrant server host | localhost |
| QDRANT_PORT | Qdrant server port | 6333 |
| CHUNK_SIZE | Document chunk size | 512 |
| CHUNK_OVERLAP | Overlap between chunks | 50 |
| TOP_K | Number of chunks to retrieve | 5 |
| HYBRID_VECTOR_WEIGHT | Weight for vector search (0-1) | 0.7 |

## Project Structure

```
RAG-chatbot/
├── app.py                 # Streamlit UI
├── config.py              # Configuration settings
├── docker-compose.yml     # Qdrant container setup
├── requirements.txt       # Python dependencies
├── .env.example           # Environment variables template
├── src/
│   ├── document_processor.py  # Document loading and chunking
│   ├── embeddings.py          # SentenceTransformers wrapper
│   ├── vector_store.py        # Qdrant operations
│   ├── bm25_index.py          # BM25 sparse retrieval
│   ├── hybrid_search.py       # RRF fusion search
│   ├── chat_history.py        # Conversation memory
│   └── rag_engine.py          # Core RAG logic
└── data/
    └── documents/             # Uploaded documents storage
```

## Performance

- Retrieval latency optimized through hybrid search (BM25 + vector similarity)
- Chunk size tuning for optimal context retrieval
- Batch embedding generation for efficient document processing

## License

MIT License
