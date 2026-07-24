"""Deterministic hashing embeddings.

No model download, no network, identical output on every machine. This is the
CI backend: it makes cache-hierarchy tests reproducible. It is NOT used for
the headline semantic hit-rate numbers, because hashed token overlap is a poor
stand-in for real semantic similarity -- see README's benchmark section.
"""

from __future__ import annotations

import hashlib
import re
from typing import Sequence

import numpy as np

from .base import l2_normalize

_TOKEN = re.compile(r"[a-z0-9]+")


class HashingEmbeddings:
    """Bag-of-tokens hashed into a fixed-width vector, then L2-normalised."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _token_index(self, token: str) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little") % self.dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in _TOKEN.findall(text.lower()):
                # Sign derived from the token keeps unrelated collisions from
                # accumulating in the same direction.
                idx = self._token_index(token)
                sign = 1.0 if self._token_index(token + "#sign") % 2 == 0 else -1.0
                out[row, idx] += sign
        return l2_normalize(out)
