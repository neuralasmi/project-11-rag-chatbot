"""
FastAPI app for RAG chatbot.
POST /query  — ask a question, get an answer with citations
GET  /health — health check
"""
import os
import time
import uuid
from pathlib import Path
from typing import Optional, List

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import httpx

from .embed import get_embedding_model, load_index
from .retriever import retrieve_chunks
from .generate import generate_answer, generate_streaming

app = FastAPI(title="RAG Chatbot API", version="1.0.0")

# Config
OLLAMA_BASE = os.getenv("OLLAMA_BASE", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
TOP_K = int(os.getenv("TOP_K", "4"))

# Global index (loaded lazily)
_vectorstore = None


def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        index_path = Path(__file__).parent.parent / "index" / "faiss_index"
        if not index_path.exists():
            raise HTTPException(
                status_code=503,
                detail="Index not found. Run `python -m app.ingest` first."
            )
        _vectorstore = load_index(str(index_path))
    return _vectorstore


class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = TOP_K
    stream: Optional[bool] = False


class SourceChunk(BaseModel):
    chunk_id: int
    text: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]
    latency_ms: int
    query_id: str


@app.get("/health")
def health():
    return {"status": "ok", "model": OLLAMA_MODEL}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    t0 = time.time()
    query_id = str(uuid.uuid4())[:8]

    vs = get_vectorstore()
    chunks = retrieve_chunks(vs, req.question, top_k=req.top_k)

    answer = generate_answer(
        question=req.question,
        context_chunks=chunks,
        ollama_base=OLLAMA_BASE,
        model=OLLAMA_MODEL,
    )

    sources = [
        SourceChunk(chunk_id=i, text=c.page_content[:300], score=c.metadata.get("score", 0.0))
        for i, c in enumerate(chunks)
    ]

    return QueryResponse(
        answer=answer,
        sources=sources,
        latency_ms=int((time.time() - t0) * 1000),
        query_id=query_id,
    )


@app.post("/query/stream")
def query_stream(req: QueryRequest):
    """Streaming version — tokens delivered as SSE."""
    t0 = time.time()
    vs = get_vectorstore()
    chunks = retrieve_chunks(vs, req.question, top_k=req.top_k)

    def event_stream():
        for token in generate_streaming(
            question=req.question,
            context_chunks=chunks,
            ollama_base=OLLAMA_BASE,
            model=OLLAMA_MODEL,
        ):
            yield f"data: {token}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"X-Query-Latency-Ms": str(int((time.time() - t0) * 1000))},
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
