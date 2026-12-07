"""Cache behaviour tests. Use the hashing backend so they are hermetic."""

from __future__ import annotations

import numpy as np
import pytest

from cdp.cache import (
    DriftDetector,
    ExactCache,
    HierarchicalCache,
    SemanticCache,
    get_redis,
)
from cdp.embed import HashingEmbeddings
from cdp.models import CustomerFact
from cdp.store import MemoryCustomerStore


@pytest.fixture
def embedder():
    return HashingEmbeddings(dim=128)


@pytest.fixture
def redis():
    # fakeredis, flushed per test.
    client = get_redis()
    client.flushall()
    return client


def test_exact_cache_roundtrip(redis):
    cache = ExactCache(redis)
    assert cache.get("c1", "hello") is None
    cache.put("c1", "hello", "world")
    hit = cache.get("c1", "hello")
    assert hit is not None and hit.response == "world" and hit.tier == "exact"


def test_exact_cache_normalizes_query(redis):
    cache = ExactCache(redis)
    cache.put("c1", "Where is my ORDER", "answer")
    # Casing and whitespace differences should still hit L1.
    assert cache.get("c1", "  where is my order ") is not None


def test_exact_cache_is_tenant_scoped(redis):
    cache = ExactCache(redis)
    cache.put("c1", "q", "a1")
    assert cache.get("c2", "q") is None


def test_semantic_hit_above_threshold(redis, embedder):
    # Hashing embeddings capture lexical overlap only, so the near-duplicate
    # shares tokens with the stored query; a real embedding model would catch
    # looser paraphrases (see scripts/threshold_sweep.py on the local model).
    cache = SemanticCache(redis, dim=embedder.dim, threshold=0.5)
    vec = embedder.encode(["my package was damaged on arrival"])[0]
    cache.put("c1", "my package was damaged on arrival", vec, "we will replace it")
    near = embedder.encode(["my package was damaged on delivery"])[0]
    hit = cache.get("c1", near)
    assert hit is not None and hit.tier == "semantic"


def test_semantic_miss_below_threshold(redis, embedder):
    cache = SemanticCache(redis, dim=embedder.dim, threshold=0.99)
    vec = embedder.encode(["refund policy question"])[0]
    cache.put("c1", "refund policy question", vec, "answer")
    far = embedder.encode(["what colour is the sky"])[0]
    assert cache.get("c1", far) is None


def test_semantic_eviction_is_bounded(redis, embedder):
    cache = SemanticCache(redis, dim=embedder.dim, threshold=0.0, max_entries_per_customer=5)
    for i in range(12):
        vec = embedder.encode([f"query number {i}"])[0]
        cache.put("c1", f"query number {i}", vec, f"answer {i}")
    assert cache.size("c1") == 5


def test_drift_fires_on_topic_change(redis, embedder):
    store = MemoryCustomerStore(embedder)
    store.upsert([
        CustomerFact("c1", "order", "bought running shoes, delivered"),
        CustomerFact("c1", "order", "bought a standing desk, delivered"),
    ])
    drift = DriftDetector(redis, store, cosine_threshold=0.9, growth_threshold=10.0)
    drift.snapshot("c1")
    assert not drift.check("c1").drifted

    # A wholly different topic should move the centroid.
    store.upsert([
        CustomerFact("c1", "ticket", "fraud alert unrecognised transaction card frozen"),
        CustomerFact("c1", "ticket", "fraud investigation account compromised suspicious login"),
    ])
    reading = drift.check("c1")
    assert reading.drifted and reading.reason == "angular"


def test_drift_fires_on_volume(redis, embedder):
    store = MemoryCustomerStore(embedder)
    store.upsert([CustomerFact("c1", "order", "bought running shoes")])
    drift = DriftDetector(redis, store, cosine_threshold=0.0, growth_threshold=0.25)
    drift.snapshot("c1")
    # Same topic, but many more facts -> volume trigger.
    for _ in range(3):
        store.upsert([CustomerFact("c1", "order", "bought running shoes")])
    reading = drift.check("c1")
    assert reading.drifted and reading.reason == "volume"


def test_hierarchical_invalidates_on_drift(redis, embedder):
    store = MemoryCustomerStore(embedder)
    store.upsert([CustomerFact("c1", "order", "bought running shoes, delivered")])
    exact = ExactCache(redis)
    semantic = SemanticCache(redis, dim=embedder.dim, threshold=0.5)
    drift = DriftDetector(redis, store, cosine_threshold=0.95, growth_threshold=0.5)
    cache = HierarchicalCache(exact, semantic, drift)

    vec = embedder.encode(["where is my order"])[0]
    cache.put("c1", "where is my order", vec, "in transit")
    assert cache.get("c1", "where is my order", vec) is not None

    # Move the customer's data enough to trip drift, then the next lookup
    # should invalidate and miss.
    store.upsert([
        CustomerFact("c1", "ticket", "fraud alert card frozen suspicious activity"),
        CustomerFact("c1", "ticket", "account compromised unauthorised access reported"),
    ])
    assert cache.get("c1", "where is my order", vec) is None
    assert cache.stats.drift_invalidations >= 1


def test_promotion_moves_semantic_hit_to_l1(redis, embedder):
    store = MemoryCustomerStore(embedder)
    exact = ExactCache(redis)
    semantic = SemanticCache(redis, dim=embedder.dim, threshold=0.4)
    cache = HierarchicalCache(exact, semantic, drift=None, promote=True)

    v1 = embedder.encode(["package damaged on arrival"])[0]
    cache.put("c1", "package damaged on arrival", v1, "replacement sent")

    # A paraphrase resolves via L2 the first time...
    v2 = embedder.encode(["package arrived damaged"])[0]
    hit = cache.get("c1", "package arrived damaged", v2)
    assert hit is not None and hit.tier == "semantic"
    assert cache.stats.promotions == 1

    # ...and via L1 (exact) on the immediate repeat of that phrasing.
    hit2 = cache.get("c1", "package arrived damaged", v2)
    assert hit2 is not None and hit2.tier == "exact"


@pytest.mark.parametrize("customer", ["*", "c?", "cust:extra", "[ab]", "a|b", "", "x" * 129])
def test_invalid_customer_cannot_widen_scan(redis, customer):
    cache = ExactCache(redis)
    cache.put("tenant-1", "question", "keep")
    with pytest.raises(ValueError):
        cache.invalidate_customer(customer)
    assert cache.get("tenant-1", "question").response == "keep"


def test_permitted_customer_invalidation(redis):
    cache = ExactCache(redis)
    for customer in ("tenant-1", "tenant_2"):
        cache.put(customer, "question", customer)
    assert cache.invalidate_customer("tenant-1") == 1
    assert cache.get("tenant_2", "question").response == "tenant_2"
