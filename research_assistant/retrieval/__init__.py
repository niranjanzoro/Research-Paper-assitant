"""Hybrid retrieval package (sentence-transformers + ChromaDB + BM25)."""

from retrieval.embeddings import embed_texts, get_embedding_model
from retrieval.vector_store import HybridRetriever, RetrievedPassage

__all__ = [
    "HybridRetriever",
    "RetrievedPassage",
    "embed_texts",
    "get_embedding_model",
]
