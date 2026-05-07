# RAG Chatbot — Retrieval-Augmented Generation System

A production-ready RAG chatbot that answers questions from custom documents using
contextual retrieval. Built with LangChain, FAISS, and a local LLM (Llama3 via Ollama).

## 🔥 What It Does

- Loads PDF/text documents and chunks them intelligently
- Embeds chunks with `sentence-transformers` and indexes them in FAISS
- Retrieves top-k relevant chunks for any query
- Generates answers using an LLM with retrieved context as grounding
- Serves via FastAPI with streaming responses
- Fully containerized with Docker

## ⚙️ Architecture

```
User Query → Embed (sentence-transformers)
          → FAISS ANN Search (top-k chunks)
          → Build context prompt
          → LLM (Ollama/Llama3)
          → Answer with citations
```

## 📁 Project Structure

```
project-11-rag-chatbot/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app + endpoints
│   ├── ingest.py             # Document loading & chunking
│   ├── embed.py              # Embedding + FAISS index build
│   ├── retriever.py          # Retrieval logic
│   └── generate.py           # LLM generation with context
├── data/
│   └── sample_docs/          # Put your PDFs/TXTs here
├── index/                    # FAISS index (generated)
├── requirements.txt
├── Dockerfile
├── docker-compose.yml        # Ollama + API server
└── README.md
```

## 🚀 Quick Start

### 1. Install

```bash
git clone https://github.com/neuralasmi/project-11-rag-chatbot.git
cd project-11-rag-chatbot
pip install -r requirements.txt
```

### 2. Start Ollama (LLM backend)

```bash
# Install Ollama from https://ollama.ai
ollama pull llama3
ollama serve
```

### 3. Ingest documents

```bash
# Place PDFs in data/sample_docs/ then:
python -m app.ingest
```

### 4. Run API

```bash
uvicorn app.main:app --reload --port 8000
```

### 5. Query

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main argument of the document?"}'
```

**Response:**
```json
{
  "answer": "Based on the retrieved context...",
  "sources": [
    {"chunk_id": 3, "text": "...", "score": 0.87}
  ],
  "latency_ms": 1240
}
```

### Docker

```bash
docker-compose up --build
```

## 🔧 Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CHUNK_SIZE` | 512 | Tokens per chunk |
| `CHUNK_OVERLAP` | 64 | Overlap between chunks |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence transformer |
| `TOP_K` | 4 | Number of chunks to retrieve |
| `LLM_MODEL` | `llama3` | Ollama model name |

## 📊 Evaluation

- **RAGAS metrics** (Faithfulness, Answer Relevancy, Context Precision)
- **Hit Rate@K** on a golden question set
- Streaming vs non-streaming latency benchmarks

## 💡 Key Features

- **Hybrid retrieval**: Combines dense (embeddings) + sparse (BM25) for better recall
- **Multi-document**: Handles multiple PDFs with metadata tracking
- **Streaming**: Token-by-token streaming responses via Server-Sent Events (SSE)
- **Citation tracing**: Each answer cites the exact chunk it came from
- **Re-ranking**: Optional cross-encoder re-ranks retrieved chunks

## 🛠️ Tech Stack

LangChain | FAISS | sentence-transformers | Ollama (Llama3) | FastAPI | Docker

## 📝 Notes

- Uses `all-MiniLM-L6-v2` (384-dim embeddings, ~22M params) — fast, no GPU needed for embedding
- LLM runs locally via Ollama — no API keys, fully private
- FAISS index is persisted to `index/` — reloaded on restart, no re-ingestion needed
