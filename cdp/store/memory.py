"""In-process customer store backed by numpy.

Exists so the full pipeline and every benchmark run on a laptop with no
Postgres. Search is an exact brute-force cosine scan -- correct, and fast
enough at the scale the benchmarks use, but O(n) per customer by design.
The pgvector backend is the one that scales.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np

from ..embed.base import cosine_matrix, l2_normalize
from ..models import CustomerFact, SearchHit


class MemoryCustomerStore:
    """Per-customer fact lists with a parallel embedding matrix."""

    def __init__(self, embedder) -> None:
        self.embedder = embedder
        self._facts: dict[str, list[CustomerFact]] = defaultdict(list)
        self._vecs: dict[str, np.ndarray] = {}

    def upsert(self, facts: Sequence[CustomerFact]) -> None:
        if not facts:
            return
        vectors = self.embedder.encode([f.index_text() for f in facts])
        by_customer: dict[str, list[int]] = defaultdict(list)
        for i, fact in enumerate(facts):
            by_customer[fact.customer_id].append(i)

        for customer_id, indices in by_customer.items():
            self._facts[customer_id].extend(facts[i] for i in indices)
            new_block = vectors[indices]
            existing = self._vecs.get(customer_id)
            self._vecs[customer_id] = (
                new_block if existing is None else np.vstack([existing, new_block])
            )

    def search(self, customer_id: str, query_vec: np.ndarray, k: int = 5) -> list[SearchHit]:
        vectors = self._vecs.get(customer_id)
        if vectors is None or len(vectors) == 0:
            return []
        scores = cosine_matrix(query_vec, vectors)
        top = np.argsort(-scores)[:k]
        return [SearchHit(fact=self._facts[customer_id][i], score=float(scores[i])) for i in top]

    def centroid(self, customer_id: str) -> np.ndarray | None:
        vectors = self._vecs.get(customer_id)
        if vectors is None or len(vectors) == 0:
            return None
        return l2_normalize(vectors.mean(axis=0))[0]

    def fact_count(self, customer_id: str) -> int:
        return len(self._facts.get(customer_id, ()))

    def customer_ids(self) -> list[str]:
        return sorted(self._facts)
