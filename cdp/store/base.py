"""Customer 360 store interface."""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

from ..models import CustomerFact, SearchHit


class CustomerStore(Protocol):
    """Stores customer facts with their embeddings and searches them by vector.

    The pgvector and in-memory implementations are interchangeable; the
    in-memory one exists so the benchmarks run without a Postgres instance.
    """

    def upsert(self, facts: Sequence[CustomerFact]) -> None: ...

    def search(
        self, customer_id: str, query_vec: np.ndarray, k: int = 5
    ) -> list[SearchHit]: ...

    def centroid(self, customer_id: str) -> np.ndarray | None:
        """Mean embedding of everything known about a customer.

        The drift detector compares successive centroids to decide whether a
        customer has changed enough to invalidate their cached answers.
        """
        ...

    def fact_count(self, customer_id: str) -> int: ...

    def customer_ids(self) -> list[str]: ...
