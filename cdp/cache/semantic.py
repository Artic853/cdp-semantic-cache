"""L2: semantic cache -- retrieve by cosine similarity, not by key equality.

Two backends behind one interface:

* `RediSearchIndex` uses Redis Stack's FT.SEARCH KNN over a HNSW vector field.
  This is the production path and the one the p99 latency target refers to.
* `BruteForceIndex` keeps a write-through numpy mirror of the vectors and
  scans them in-process, hydrating from Redis on cold start. It exists so the
  system runs against a plain Redis (or fakeredis) with no search module.

Both are per-customer namespaced. A cached answer is only reusable for the
tenant it was generated for.

The similarity threshold is the whole safety story of this tier. Too low and
you serve a confidently wrong answer to a different question; there is no
error signal when that happens, which is what makes semantic caching risky in
production. `scripts/threshold_sweep.py` measures the false-hit rate against
a labelled set so the number is chosen from data rather than vibes.
"""

from __future__ import annotations

import struct
import time
import uuid
from typing import Iterable

import numpy as np

from ..embed.base import cosine_matrix, l2_normalize
from ..models import CacheHit
from .keys import semantic_index_key, semantic_key


def _pack(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def _unpack(raw: bytes, dim: int) -> np.ndarray:
    return np.frombuffer(raw, dtype=np.float32, count=dim)


class BruteForceIndex:
    """Write-through numpy mirror over Redis-persisted entries."""

    def __init__(self, client, dim: int, namespace: str = "cdp") -> None:
        self.client = client
        self.dim = dim
        self.namespace = namespace
        self._vecs: dict[str, np.ndarray] = {}
        self._ids: dict[str, list[str]] = {}
        self._hydrated: set[str] = set()

    def _hydrate(self, customer_id: str) -> None:
        if customer_id in self._hydrated:
            return
        self._hydrated.add(customer_id)
        idx_key = semantic_index_key(customer_id, self.namespace)
        entry_ids = [
            e.decode() if isinstance(e, bytes) else e
            for e in self.client.zrange(idx_key, 0, -1)
        ]
        vectors, kept = [], []
        for entry_id in entry_ids:
            raw = self.client.hget(semantic_key(customer_id, entry_id, self.namespace), "vec")
            if raw:
                vectors.append(_unpack(raw, self.dim))
                kept.append(entry_id)
        if kept:
            self._vecs[customer_id] = np.vstack(vectors)
            self._ids[customer_id] = kept

    def add(self, customer_id: str, entry_id: str, vec: np.ndarray) -> None:
        self._hydrate(customer_id)
        vec = l2_normalize(vec)[0].reshape(1, -1)
        existing = self._vecs.get(customer_id)
        self._vecs[customer_id] = vec if existing is None else np.vstack([existing, vec])
        self._ids.setdefault(customer_id, []).append(entry_id)

    def query(self, customer_id: str, vec: np.ndarray, k: int) -> list[tuple[str, float]]:
        self._hydrate(customer_id)
        vectors = self._vecs.get(customer_id)
        if vectors is None or len(vectors) == 0:
            return []
        scores = cosine_matrix(vec, vectors)
        top = np.argsort(-scores)[:k]
        return [(self._ids[customer_id][i], float(scores[i])) for i in top]

    def drop(self, customer_id: str, entry_ids: Iterable[str]) -> None:
        self._hydrate(customer_id)
        doomed = set(entry_ids)
        ids = self._ids.get(customer_id)
        if not ids:
            return
        keep = [i for i, e in enumerate(ids) if e not in doomed]
        if keep:
            self._vecs[customer_id] = self._vecs[customer_id][keep]
            self._ids[customer_id] = [ids[i] for i in keep]
        else:
            self._vecs.pop(customer_id, None)
            self._ids.pop(customer_id, None)


class RediSearchIndex:
    """FT.SEARCH KNN over a HNSW vector field, one shared index, tag-filtered.

    A single index with a TAG field on customer_id is used rather than an index
    per customer: RediSearch indexes are not free, and tenant counts run to the
    millions. The KNN query applies the tag filter as a pre-filter.
    """

    def __init__(self, client, dim: int, namespace: str = "cdp", m: int = 16,
                 ef_construction: int = 200, ef_runtime: int = 64) -> None:
        self.client = client
        self.dim = dim
        self.namespace = namespace
        self.index_name = f"{namespace}_l2_idx"
        self.ef_runtime = ef_runtime
        self._ensure_index(m, ef_construction)

    def _ensure_index(self, m: int, ef_construction: int) -> None:
        from redis.commands.search.field import TagField, VectorField

        try:
            # redis-py >= 6 renamed this module to snake_case.
            from redis.commands.search.index_definition import (
                IndexDefinition,
                IndexType,
            )
        except ImportError:  # redis-py < 6
            from redis.commands.search.indexDefinition import (
                IndexDefinition,
                IndexType,
            )

        try:
            self.client.ft(self.index_name).info()
            return
        except Exception:
            pass

        schema = (
            TagField("customer_id"),
            VectorField(
                "vec",
                "HNSW",
                {
                    "TYPE": "FLOAT32",
                    "DIM": self.dim,
                    "DISTANCE_METRIC": "COSINE",
                    "M": m,
                    "EF_CONSTRUCTION": ef_construction,
                },
            ),
        )
        definition = IndexDefinition(prefix=[f"{self.namespace}:l2:"], index_type=IndexType.HASH)
        self.client.ft(self.index_name).create_index(schema, definition=definition)

    def add(self, customer_id: str, entry_id: str, vec: np.ndarray) -> None:
        # Document fields are written by SemanticCache.put; nothing extra here.
        return

    def query(self, customer_id: str, vec: np.ndarray, k: int) -> list[tuple[str, float]]:
        from redis.commands.search.query import Query

        from .keys import validate_customer_id
        escaped = validate_customer_id(customer_id).replace("-", r"\-")
        q = (
            Query(f"(@customer_id:{{{escaped}}})=>[KNN {k} @vec $bv AS score]")
            .sort_by("score")
            .return_fields("score")
            .dialect(2)
        )
        res = self.client.ft(self.index_name).search(
            q, query_params={"bv": _pack(l2_normalize(vec)[0])}
        )
        out = []
        for doc in res.docs:
            key = doc.id.decode() if isinstance(doc.id, bytes) else doc.id
            entry_id = key.rsplit(":", 1)[-1]
            # RediSearch returns cosine DISTANCE; similarity is 1 - distance.
            out.append((entry_id, 1.0 - float(doc.score)))
        return out

    def drop(self, customer_id: str, entry_ids: Iterable[str]) -> None:
        return  # deleting the hash removes it from the index


class SemanticCache:
    """Similarity-thresholded response cache."""

    def __init__(
        self,
        client,
        dim: int,
        # Calibrated, not guessed. See scripts/threshold_sweep.py: 0.60 is the
        # most permissive cutoff that produces zero false hits on the labelled
        # intent pairs for all-MiniLM-L6-v2. Retune per embedding model.
        threshold: float = 0.60,
        ttl_s: int = 3600,
        max_entries_per_customer: int = 512,
        namespace: str = "cdp",
        index=None,
    ) -> None:
        self.client = client
        self.dim = dim
        self.threshold = threshold
        self.ttl_s = ttl_s
        self.max_entries = max_entries_per_customer
        self.namespace = namespace
        self.index = index if index is not None else BruteForceIndex(client, dim, namespace)

    def get(self, customer_id: str, query_vec: np.ndarray) -> CacheHit | None:
        candidates = self.index.query(customer_id, query_vec, k=1)
        if not candidates:
            return None
        entry_id, score = candidates[0]
        if score < self.threshold:
            return None

        key = semantic_key(customer_id, entry_id, self.namespace)
        payload = self.client.hgetall(key)
        if not payload:
            # Entry expired out from under the index; treat as a miss and let
            # the caller regenerate.
            self.index.drop(customer_id, [entry_id])
            return None

        response = payload.get(b"response") or payload.get("response")
        created = payload.get(b"created_at") or payload.get("created_at")
        if isinstance(response, bytes):
            response = response.decode("utf-8")
        age = time.time() - float(created) if created else 0.0
        return CacheHit(tier="semantic", response=response, score=score, key=key, age_s=age)

    def put(self, customer_id: str, query: str, query_vec: np.ndarray, response: str) -> str:
        entry_id = uuid.uuid4().hex[:16]
        key = semantic_key(customer_id, entry_id, self.namespace)
        idx_key = semantic_index_key(customer_id, self.namespace)
        now = time.time()

        pipe = self.client.pipeline()
        pipe.hset(
            key,
            mapping={
                "response": response,
                "query": query,
                "customer_id": customer_id,
                "created_at": repr(now),
                "vec": _pack(l2_normalize(query_vec)[0]),
            },
        )
        pipe.expire(key, self.ttl_s)
        pipe.zadd(idx_key, {entry_id: now})
        pipe.execute()

        self.index.add(customer_id, entry_id, query_vec)
        self._evict_if_needed(customer_id)
        return key

    def _evict_if_needed(self, customer_id: str) -> None:
        """Keep the per-customer entry count bounded, oldest first.

        Bounded per tenant rather than globally so one heavy customer cannot
        evict everybody else's cache.
        """
        idx_key = semantic_index_key(customer_id, self.namespace)
        count = self.client.zcard(idx_key)
        overflow = int(count) - self.max_entries
        if overflow <= 0:
            return
        doomed = [
            e.decode() if isinstance(e, bytes) else e
            for e in self.client.zrange(idx_key, 0, overflow - 1)
        ]
        pipe = self.client.pipeline()
        for entry_id in doomed:
            pipe.delete(semantic_key(customer_id, entry_id, self.namespace))
        pipe.zrem(idx_key, *doomed)
        pipe.execute()
        self.index.drop(customer_id, doomed)

    def invalidate_customer(self, customer_id: str) -> int:
        idx_key = semantic_index_key(customer_id, self.namespace)
        entry_ids = [
            e.decode() if isinstance(e, bytes) else e
            for e in self.client.zrange(idx_key, 0, -1)
        ]
        if not entry_ids:
            return 0
        pipe = self.client.pipeline()
        for entry_id in entry_ids:
            pipe.delete(semantic_key(customer_id, entry_id, self.namespace))
        pipe.delete(idx_key)
        pipe.execute()
        self.index.drop(customer_id, entry_ids)
        return len(entry_ids)

    def size(self, customer_id: str) -> int:
        return int(self.client.zcard(semantic_index_key(customer_id, self.namespace)))
