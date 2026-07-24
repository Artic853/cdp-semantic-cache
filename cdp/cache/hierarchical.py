"""The cache hierarchy: exact -> semantic, with drift-gated invalidation.

Lookup order is by cost. L1 is one hash read. L2 costs an embedding plus a
vector search. Generation costs an LLM call. Each tier is tried only when the
cheaper one misses.

Drift is checked *before* serving, not on a timer. A cached answer that
survives the drift check is fresh with respect to the customer's data, which
is a stronger guarantee than "written less than an hour ago".
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..models import CacheHit
from .drift import DriftDetector
from .exact import ExactCache
from .semantic import SemanticCache


@dataclass
class CacheStats:
    exact_hits: int = 0
    semantic_hits: int = 0
    misses: int = 0
    drift_invalidations: int = 0
    entries_dropped: int = 0
    promotions: int = 0
    drift_reasons: dict[str, int] = field(default_factory=dict)

    @property
    def lookups(self) -> int:
        return self.exact_hits + self.semantic_hits + self.misses

    @property
    def hit_rate(self) -> float:
        return (self.exact_hits + self.semantic_hits) / self.lookups if self.lookups else 0.0

    @property
    def exact_hit_rate(self) -> float:
        return self.exact_hits / self.lookups if self.lookups else 0.0

    @property
    def semantic_hit_rate(self) -> float:
        return self.semantic_hits / self.lookups if self.lookups else 0.0


class HierarchicalCache:
    def __init__(
        self,
        exact: ExactCache,
        semantic: SemanticCache,
        drift: DriftDetector | None = None,
        check_drift: bool = True,
        promote: bool = True,
    ) -> None:
        self.exact = exact
        self.semantic = semantic
        self.drift = drift
        self.check_drift = check_drift and drift is not None
        self.promote = promote
        self.stats = CacheStats()

    def _maybe_invalidate(self, customer_id: str) -> bool:
        """Returns True when the customer's cache was invalidated."""
        if not self.check_drift:
            return False
        reading = self.drift.check(customer_id)
        if not reading.drifted:
            return False
        dropped = self.exact.invalidate_customer(customer_id)
        dropped += self.semantic.invalidate_customer(customer_id)
        self.stats.drift_invalidations += 1
        self.stats.entries_dropped += dropped
        self.stats.drift_reasons[reading.reason] = (
            self.stats.drift_reasons.get(reading.reason, 0) + 1
        )
        # Re-baseline, so one change does not invalidate on every later lookup.
        self.drift.snapshot(customer_id)
        return True

    def get(
        self, customer_id: str, query: str, query_vec: np.ndarray | None = None
    ) -> CacheHit | None:
        self._maybe_invalidate(customer_id)

        hit = self.exact.get(customer_id, query)
        if hit is not None:
            self.stats.exact_hits += 1
            return hit

        if query_vec is not None:
            hit = self.semantic.get(customer_id, query_vec)
            if hit is not None:
                self.stats.semantic_hits += 1
                if self.promote:
                    # Promote to L1 under *this* phrasing. Without it, a
                    # phrasing that resolves semantically pays for a vector
                    # search on every repeat, and L1 hit rate actually falls
                    # as the semantic tier absorbs traffic that L1 would
                    # otherwise have served.
                    self.exact.put(customer_id, query, hit.response)
                    self.stats.promotions += 1
                return hit

        self.stats.misses += 1
        return None

    def put(self, customer_id: str, query: str, query_vec: np.ndarray, response: str) -> None:
        """Populate both tiers.

        Writing L1 as well as L2 means the identical query repeats at hash cost
        instead of paying for a vector search every time.
        """
        self.exact.put(customer_id, query, response)
        self.semantic.put(customer_id, query, query_vec, response)
        if self.drift is not None and self.drift._load(customer_id) is None:
            # First write for this customer establishes the drift baseline.
            self.drift.snapshot(customer_id)

    def invalidate_customer(self, customer_id: str) -> int:
        return self.exact.invalidate_customer(customer_id) + self.semantic.invalidate_customer(
            customer_id
        )
