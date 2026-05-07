"""
Embedding utilities — build and load FAISS index.
"""
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384  # all-MiniLM-L6-v2 output dimension


def get_embedding_model(model_name: str = EMBEDDING_MODEL):
    return HuggingFaceEmbeddings(model_name=model_name)


def load_index(index_path: str):
    """Load a persisted FAISS index."""
    embeddings = get_embedding_model()
    return FAISS.load_local(
        index_path,
        embeddings,
        allow_dangerous_deserialization=True,
    )
