"""
Document ingestion: load PDFs, chunk, embed, build FAISS index.
"""
import os
import hashlib
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DATA_DIR = Path(__file__).parent.parent / "data" / "sample_docs"
INDEX_DIR = Path(__file__).parent.parent / "index"

CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_documents(data_dir: Path = None) -> List:
    """Load all PDFs and TXTs from data directory."""
    data_dir = data_dir or DATA_DIR
    docs = []

    if not data_dir.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        # Create a sample text file for first run
        sample = data_dir / "sample.txt"
        sample.write_text(
            "Machine Learning Engineering involves taking ML models from prototype to "
            "production. Key skills include: data pipelines (Apache Airflow, Prefect), "
            "model serving (FastAPI, Triton), experiment tracking (MLflow, W&B), and "
            "feature stores (Feast, Tecton). A strong ML engineer understands both the "
            "statistical foundations and the software engineering best practices needed "
            "to build reliable, scalable ML systems."
        )
        print(f"Created sample document at {sample}")

    for f in data_dir.iterdir():
        if f.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(f))
            docs.extend(loader.load())
        elif f.suffix.lower() in (".txt", ".md"):
            loader = TextLoader(str(f), encoding="utf-8")
            docs.extend(loader.load())
    return docs


def chunk_documents(docs: List, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
    """Split documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(docs)


def build_index(chunks: List, embedding_model: str = EMBEDDING_MODEL, index_dir: Path = None):
    """Build FAISS index from chunks and save to disk."""
    index_dir = index_dir or INDEX_DIR
    index_dir.mkdir(parents=True, exist_ok=True)

    print(f"Embedding {len(chunks)} chunks with {embedding_model}...")
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)

    print("Building FAISS index...")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    index_path = index_dir / "faiss_index"
    vectorstore.save_local(str(index_path))
    print(f"Index saved to {index_path}")
    return vectorstore


def main():
    print("Loading documents...")
    docs = load_documents()
    print(f"Loaded {len(docs)} documents")

    chunks = chunk_documents(docs)
    print(f"Created {len(chunks)} chunks")

    build_index(chunks)
    print("Ingestion complete!")


if __name__ == "__main__":
    main()
