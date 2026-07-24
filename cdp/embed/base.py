"""Embedding backend protocol and shared vector helpers."""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np


class EmbeddingBackend(Protocol):
    """Anything that turns text into unit-norm float32 vectors.

    Implementations must return L2-normalised rows so that a dot product is
    the cosine similarity. Every consumer in this package relies on that.
    """

    name: str
    dim: int

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return an (len(texts), dim) float32 array of unit-norm rows."""
        ...


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Scale each row to unit length, leaving all-zero rows untouched."""
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (matrix / norms).astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors, normalising defensively."""
    a = l2_normalize(a)[0]
    b = l2_normalize(b)[0]
    return float(np.dot(a, b))


def cosine_matrix(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity of one query against every row of `matrix`."""
    if matrix.size == 0:
        return np.zeros(0, dtype=np.float32)
    q = l2_normalize(query)[0]
    return l2_normalize(matrix) @ q
