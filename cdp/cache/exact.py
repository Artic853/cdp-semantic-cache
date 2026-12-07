"""L1: exact-match cache over Redis hashes.

Cheapest tier. One round trip, no vector maths. Handles the large fraction of
production traffic that is literally the same question asked again -- retries,
refreshes, dashboard polls, and templated queries.
"""

from __future__ import annotations

import time

from ..models import CacheHit
from .keys import exact_key, validate_customer_id


class ExactCache:
    def __init__(self, client, ttl_s: int = 3600, namespace: str = "cdp") -> None:
        self.client = client
        self.ttl_s = ttl_s
        self.namespace = namespace

    def get(self, customer_id: str, query: str) -> CacheHit | None:
        key = exact_key(customer_id, query, self.namespace)
        payload = self.client.hgetall(key)
        if not payload:
            return None
        response = payload.get(b"response") or payload.get("response")
        created = payload.get(b"created_at") or payload.get("created_at")
        if response is None:
            return None
        if isinstance(response, bytes):
            response = response.decode("utf-8")
        age = time.time() - float(created) if created else 0.0
        return CacheHit(tier="exact", response=response, score=1.0, key=key, age_s=age)

    def put(self, customer_id: str, query: str, response: str) -> str:
        key = exact_key(customer_id, query, self.namespace)
        pipe = self.client.pipeline()
        pipe.hset(key, mapping={"response": response, "created_at": repr(time.time())})
        pipe.expire(key, self.ttl_s)
        pipe.execute()
        return key

    def invalidate_customer(self, customer_id: str) -> int:
        """Drop every L1 entry for one customer.

        SCAN rather than KEYS: this runs on the drift-detection path, which in
        production shares a Redis with live traffic, and KEYS blocks the server
        for the whole scan.
        """
        pattern = f"{self.namespace}:l1:{validate_customer_id(customer_id)}:*"
        removed = 0
        for key in self.client.scan_iter(match=pattern, count=500):
            removed += int(self.client.delete(key))
        return removed
