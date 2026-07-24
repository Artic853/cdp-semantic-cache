"""Embedding and store invariants."""

from __future__ import annotations

import numpy as np

from cdp.embed import HashingEmbeddings, cosine
from cdp.embed.base import l2_normalize
from cdp.models import CustomerFact
from cdp.store import MemoryCustomerStore


def test_embeddings_are_unit_norm():
    emb = HashingEmbeddings(dim=64)
    vecs = emb.encode(["hello world", "another string", ""])
    norms = np.linalg.norm(vecs, axis=1)
    # Empty string yields a zero vector, which l2_normalize leaves at norm 0.
    assert np.allclose(norms[:2], 1.0, atol=1e-5)


def test_hashing_is_deterministic():
    a = HashingEmbeddings(dim=64).encode(["repeatable"])
    b = HashingEmbeddings(dim=64).encode(["repeatable"])
    assert np.array_equal(a, b)


def test_cosine_bounds():
    emb = HashingEmbeddings(dim=64)
    v = emb.encode(["identical text"])[0]
    assert cosine(v, v) > 0.999


def test_store_search_ranks_relevant_first():
    emb = HashingEmbeddings(dim=256)
    store = MemoryCustomerStore(emb)
    store.upsert([
        CustomerFact("c1", "order", "noise cancelling headphones delivered"),
        CustomerFact("c1", "order", "espresso machine returned"),
        CustomerFact("c1", "ticket", "warranty claim on the standing desk"),
    ])
    q = emb.encode(["headphones order"])[0]
    hits = store.search("c1", q, k=3)
    assert hits[0].fact.text.startswith("noise cancelling headphones")


def test_store_scopes_by_customer():
    emb = HashingEmbeddings(dim=64)
    store = MemoryCustomerStore(emb)
    store.upsert([CustomerFact("c1", "order", "a"), CustomerFact("c2", "order", "b")])
    q = emb.encode(["anything"])[0]
    assert all(h.fact.customer_id == "c1" for h in store.search("c1", q))


def test_centroid_is_unit_norm():
    emb = HashingEmbeddings(dim=64)
    store = MemoryCustomerStore(emb)
    store.upsert([CustomerFact("c1", "order", f"item {i}") for i in range(5)])
    centroid = store.centroid("c1")
    assert abs(np.linalg.norm(centroid) - 1.0) < 1e-5


def test_l2_normalize_handles_zero_rows():
    out = l2_normalize(np.zeros((2, 4), dtype=np.float32))
    assert np.all(np.isfinite(out))
