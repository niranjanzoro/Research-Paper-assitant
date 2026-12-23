"""Embedding-model-aware tokenizer and token limit helpers."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Protocol


class TokenizerLike(Protocol):
    """Minimal tokenizer protocol compatible with HuggingFace tokenizers."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...
    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str: ...


@lru_cache(maxsize=4)
def get_embedding_tokenizer_and_limit(
    model_name: str = "BAAI/bge-small-en-v1.5",
) -> tuple[Any, int]:
    """Load the embedding model's tokenizer and effective max token limit.

    Reads `model.max_seq_length` from SentenceTransformer and reserves 2 tokens
    for special tokens ([CLS]/[SEP]) so chunks never exceed the model's window.
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    max_seq = int(getattr(model, "max_seq_length", 512) or 512)
    effective_limit = max(16, max_seq - 2)
    return model.tokenizer, effective_limit


def count_tokens(text: str, tokenizer: TokenizerLike) -> int:
    """Count exact tokens using the embedding model's tokenizer."""
    if not text:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False))
