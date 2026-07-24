"""Embedding backends and the factory that picks between them."""

from __future__ import annotations

import os

from .base import EmbeddingBackend, cosine, cosine_matrix, l2_normalize
from .hashing import HashingEmbeddings
from .local import LocalEmbeddings

__all__ = [
    "EmbeddingBackend",
    "HashingEmbeddings",
    "LocalEmbeddings",
    "cosine",
    "cosine_matrix",
    "l2_normalize",
    "get_backend",
]


def get_backend(kind: str | None = None) -> EmbeddingBackend:
    """Resolve an embedding backend by name, defaulting to $CDP_EMBEDDINGS.

    "local"   - sentence-transformers, the default for benchmarks
    "bedrock" - AWS Titan, requires boto3 + credentials
    "hashing" - deterministic, offline, used by CI
    """
    kind = (kind or os.getenv("CDP_EMBEDDINGS") or "local").lower()
    if kind == "local":
        return LocalEmbeddings()
    if kind == "bedrock":
        from .bedrock import BedrockEmbeddings

        return BedrockEmbeddings(region=os.getenv("AWS_REGION"))
    if kind == "hashing":
        return HashingEmbeddings()
    raise ValueError(f"unknown embedding backend: {kind!r}")
