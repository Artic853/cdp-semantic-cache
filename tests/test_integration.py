"""Integration tests against real Redis and pgvector.

Skipped unless CDP_REDIS_URL / CDP_POSTGRES_DSN point at live services, so the
default `pytest` run stays hermetic. CI provides both via service containers
(redis-stack for the RediSearch path, pgvector/pgvector for the store).

    pytest -m integration
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from cdp.embed import HashingEmbeddings
from cdp.models import CustomerFact

pytestmark = pytest.mark.integration

REDIS_URL = os.getenv("CDP_REDIS_URL")
PG_DSN = os.getenv("CDP_POSTGRES_DSN")


@pytest.mark.skipif(not REDIS_URL, reason="needs CDP_REDIS_URL")
def test_redisearch_semantic_hit():
    from cdp.cache import RediSearchIndex, SemanticCache, get_redis, has_redisearch

    client = get_redis()
    client.flushall()
    emb = HashingEmbeddings(dim=128)
    index = RediSearchIndex(client, dim=emb.dim) if has_redisearch(client) else None
    cache = SemanticCache(client, dim=emb.dim, threshold=0.5, index=index)

    vec = emb.encode(["my package was damaged on arrival"])[0]
    cache.put("c1", "my package was damaged on arrival", vec, "replacement sent")
    near = emb.encode(["my package was damaged on delivery"])[0]
    hit = cache.get("c1", near)
    assert hit is not None and hit.tier == "semantic"


@pytest.mark.skipif(not PG_DSN, reason="needs CDP_POSTGRES_DSN")
def test_pgvector_store_search_and_centroid():
    from cdp.store.pgvector import PgVectorCustomerStore

    emb = HashingEmbeddings(dim=128)
    store = PgVectorCustomerStore(PG_DSN, emb)
    store.upsert([
        CustomerFact("itest-c1", "order", "noise cancelling headphones delivered"),
        CustomerFact("itest-c1", "order", "espresso machine returned"),
    ])
    q = emb.encode(["headphones order"])[0]
    hits = store.search("itest-c1", q, k=2)
    assert hits and hits[0].fact.customer_id == "itest-c1"
    centroid = store.centroid("itest-c1")
    assert centroid is not None and abs(np.linalg.norm(centroid) - 1.0) < 1e-4
