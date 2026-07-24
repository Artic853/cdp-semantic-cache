"""Customer 360 stores."""

from __future__ import annotations

import os

from .base import CustomerStore
from .memory import MemoryCustomerStore

__all__ = ["CustomerStore", "MemoryCustomerStore", "get_store"]


def get_store(embedder, dsn: str | None = None) -> CustomerStore:
    """Return a pgvector store when a DSN is configured, else in-memory."""
    dsn = dsn or os.getenv("CDP_POSTGRES_DSN")
    if dsn:
        from .pgvector import PgVectorCustomerStore

        return PgVectorCustomerStore(dsn, embedder)
    return MemoryCustomerStore(embedder)
