"""Local sentence-transformers embedding wrapper."""

from __future__ import annotations

from functools import lru_cache

from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=2)
def get_embedding_model(model_name: str = "BAAI/bge-small-en-v1.5") -> SentenceTransformer:
    """Load and cache the local SentenceTransformer embedding model."""
    return SentenceTransformer(model_name)


def embed_texts(texts: list[str], model_name: str = "BAAI/bge-small-en-v1.5") -> list[list[float]]:
    """Compute normalized dense embeddings for a list of texts."""
    if not texts:
        return []
    model = get_embedding_model(model_name)
    vectors = model.encode(texts, normalize_embeddings=True)
    return [v.tolist() for v in vectors]
