"""Embedding drift detection and automatic cache invalidation.

The problem this solves: a semantic cache keyed on the *question* goes stale
when the *customer* changes. TTLs are a blunt instrument here -- too short and
the cache stops paying for itself, too long and you answer "what's my order
status?" from a snapshot taken before the refund. Neither setting is right,
because time is not the thing that changed.

What actually changed is the customer's data. So the invalidation signal is
derived from the data: keep the centroid of a customer's fact embeddings, and
when it moves far enough, drop that customer's cached answers.

Two triggers, both cheap:

* Angular drift -- cosine between the centroid at cache-fill time and the
  current centroid falls below `cosine_threshold`. Catches a change in what
  the customer's data is *about* (new complaint topic, new product line).
* Volume drift -- fact count grows by more than `growth_threshold` since the
  snapshot. Catches the case where many facts arrive that are individually
  on-topic, so the centroid barely moves, but the answer should still change.

Volume drift matters more than it looks. Appending N similar facts to a
centroid of N existing similar facts moves the angle almost not at all, so
angular drift alone would sit there serving a stale answer indefinitely.

Both are deliberately one-directional: they can only trigger invalidation,
never extend a cached entry's life. A bug in drift detection should cost cache
hit rate, not correctness.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..embed.base import cosine, l2_normalize
from .keys import centroid_key


@dataclass
class DriftSnapshot:
    """What a customer looked like when their cache was last filled."""

    centroid: np.ndarray
    fact_count: int
    ts: float


@dataclass
class DriftReading:
    customer_id: str
    drifted: bool
    reason: str
    angular_drift: float  # 1 - cosine(old, new); 0.0 means identical
    growth: float  # fractional increase in fact count
    age_s: float


class DriftDetector:
    """Persists per-customer snapshots in Redis and compares against the store."""

    def __init__(
        self,
        client,
        store,
        cosine_threshold: float = 0.98,
        growth_threshold: float = 0.25,
        namespace: str = "cdp",
    ) -> None:
        self.client = client
        self.store = store
        self.cosine_threshold = cosine_threshold
        self.growth_threshold = growth_threshold
        self.namespace = namespace

    # -- snapshot persistence ------------------------------------------------

    def _load(self, customer_id: str) -> DriftSnapshot | None:
        payload = self.client.hgetall(centroid_key(customer_id, self.namespace))
        if not payload:
            return None
        raw = payload.get(b"centroid") or payload.get("centroid")
        count = payload.get(b"fact_count") or payload.get("fact_count")
        ts = payload.get(b"ts") or payload.get("ts")
        if raw is None:
            return None
        return DriftSnapshot(
            centroid=np.frombuffer(raw, dtype=np.float32),
            fact_count=int(count or 0),
            ts=float(ts or 0.0),
        )

    def snapshot(self, customer_id: str) -> DriftSnapshot | None:
        """Record the customer's current state as the new baseline."""
        centroid = self.store.centroid(customer_id)
        if centroid is None:
            return None
        snap = DriftSnapshot(
            centroid=l2_normalize(centroid)[0],
            fact_count=self.store.fact_count(customer_id),
            ts=time.time(),
        )
        self.client.hset(
            centroid_key(customer_id, self.namespace),
            mapping={
                "centroid": snap.centroid.astype(np.float32).tobytes(),
                "fact_count": str(snap.fact_count),
                "ts": repr(snap.ts),
            },
        )
        return snap

    # -- detection -----------------------------------------------------------

    def check(self, customer_id: str) -> DriftReading:
        previous = self._load(customer_id)
        current_centroid = self.store.centroid(customer_id)
        current_count = self.store.fact_count(customer_id)

        if previous is None or current_centroid is None:
            # No baseline yet. Not drift -- there is nothing cached against a
            # prior state to be wrong about.
            return DriftReading(customer_id, False, "no-baseline", 0.0, 0.0, 0.0)

        similarity = cosine(previous.centroid, current_centroid)
        angular = max(0.0, 1.0 - similarity)
        growth = (
            (current_count - previous.fact_count) / previous.fact_count
            if previous.fact_count
            else float(current_count > 0)
        )
        age = time.time() - previous.ts

        if similarity < self.cosine_threshold:
            return DriftReading(customer_id, True, "angular", angular, growth, age)
        if growth > self.growth_threshold:
            return DriftReading(customer_id, True, "volume", angular, growth, age)
        return DriftReading(customer_id, False, "stable", angular, growth, age)

    def staleness(self, customer_id: str) -> float:
        """Angular drift as a 0..1 metric, for the observability dashboard."""
        return self.check(customer_id).angular_drift
