"""
LLM generation with retrieved context — via Ollama REST API (no LangChain dep).
"""
import json
import httpx
from typing import List, Iterator

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful AI assistant. Use the provided context to answer the user's question. "
    "If the answer is not in the context, say you don't know. "
    "Always cite which document chunk your answer comes from."
)


def build_prompt(question: str, context_chunks: List) -> str:
    """Assemble a prompt with retrieved context."""
    context_text = "\n\n".join(
        f"[Chunk {i+1}]\n{c.page_content}"
        for i, c in enumerate(context_chunks)
    )
    return (
        f"Context:\n{context_text}\n\n"
        f"Question: {question}\n\n"
        f"Answer (cite your sources):"
    )


def generate_answer(
    question: str,
    context_chunks: List,
    ollama_base: str = "http://localhost:11434",
    model: str = "llama3",
) -> str:
    """Get a non-streaming answer from Ollama."""
    prompt = build_prompt(question, context_chunks)
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.2, "top_p": 0.9},
    }
    try:
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(f"{ollama_base}/api/generate", json=payload)
            resp.raise_for_status()
            return resp.json().get("response", "").strip()
    except httpx.ConnectError:
        return f"[Ollama not running at {ollama_base}. Start with: ollama serve]"
    except Exception as e:
        return f"[Error: {e}]"


def generate_streaming(
    question: str,
    context_chunks: List,
    ollama_base: str = "http://localhost:11434",
    model: str = "llama3",
) -> Iterator[str]:
    """Yield tokens as they arrive (SSE-compatible)."""
    prompt = build_prompt(question, context_chunks)
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {"temperature": 0.2, "top_p": 0.9},
    }
    try:
        with httpx.Client(timeout=120.0) as client:
            with client.stream("POST", f"{ollama_base}/api/generate", json=payload) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if line:
                        try:
                            data = json.loads(line)
                            token = data.get("response", "")
                            if token:
                                yield token
                        except json.JSONDecodeError:
                            continue
    except Exception as e:
        yield f"[Error: {e}]"
