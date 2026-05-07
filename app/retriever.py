"""
Retrieval: FAISS similarity search with metadata.
"""
from typing import List
from langchain_core.documents import Document

TOP_K = 4


def retrieve_chunks(vectorstore, query: str, top_k: int = TOP_K) -> List[Document]:
    """Retrieve top-k most relevant chunks for a query."""
    docs_with_scores = vectorstore.similarity_search_with_score(query, k=top_k)
    return [doc for doc, score in docs_with_scores]
