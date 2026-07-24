"""Domain types shared across the store, cache, and router."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

# The unstructured surfaces we embed for a customer. Orders are structured and
# get serialised to text before embedding so one index covers both.
FactKind = Literal["order", "transcript", "ticket", "preference", "profile"]


@dataclass(frozen=True)
class CustomerFact:
    """One embeddable fact about a customer."""

    customer_id: str
    kind: FactKind
    text: str
    ts: float = field(default_factory=time.time)
    meta: dict[str, Any] = field(default_factory=dict)

    def index_text(self) -> str:
        """Text actually fed to the embedding model."""
        return f"[{self.kind}] {self.text}"


@dataclass
class SearchHit:
    fact: CustomerFact
    score: float


@dataclass
class CacheHit:
    """Result of a cache lookup, tagged with which tier answered."""

    tier: Literal["exact", "semantic"]
    response: str
    score: float
    key: str
    age_s: float


@dataclass
class RouteResult:
    """Everything the router did for one query, for metrics and debugging."""

    query: str
    customer_id: str
    response: str
    source: Literal["exact", "semantic", "generated"]
    latency_ms: float
    similarity: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retrieved: list[SearchHit] = field(default_factory=list)

    @property
    def was_cached(self) -> bool:
        return self.source != "generated"
