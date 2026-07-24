"""Router and cost-accounting tests."""

from __future__ import annotations

from cdp.cache import DriftDetector, ExactCache, HierarchicalCache, SemanticCache, get_redis
from cdp.embed import HashingEmbeddings
from cdp.llm import OfflineGenerator, estimate_tokens
from cdp.router import CacheAwareRouter
from cdp.store import MemoryCustomerStore
from cdp.synthetic import make_population, make_workload


def build_router(threshold=0.5, check_drift=False):
    emb = HashingEmbeddings(dim=256)
    redis = get_redis()
    redis.flushall()
    store = MemoryCustomerStore(emb)
    exact = ExactCache(redis)
    semantic = SemanticCache(redis, dim=emb.dim, threshold=threshold)
    drift = DriftDetector(redis, store)
    cache = HierarchicalCache(exact, semantic, drift, check_drift=check_drift)
    router = CacheAwareRouter(emb, store, cache, OfflineGenerator(latency_ms=0.0))
    return router, store


def test_first_query_generates_then_repeat_hits():
    router, store = build_router()
    for c in make_population(3):
        store.upsert(c.facts)
    first = router.query("cust-00000", "where is my order")
    assert first.source == "generated"
    second = router.query("cust-00000", "where is my order")
    assert second.source == "exact" and second.was_cached


def test_savings_are_nonnegative_and_bounded():
    router, store = build_router()
    population = make_population(20)
    for c in population:
        store.upsert(c.facts)
    for cid, q in make_workload(population, 300):
        router.query(cid, q)
    m = router.metrics
    assert 0.0 <= m.savings_pct <= 100.0
    assert m.actual_cost_usd <= m.baseline_cost_usd
    # Every cached response is one avoided generation.
    assert m.tokens_avoided > 0


def test_cost_accounting_matches_hit_count():
    router, store = build_router()
    population = make_population(10)
    for c in population:
        store.upsert(c.facts)
    for cid, q in make_workload(population, 200):
        router.query(cid, q)
    stats = router.cache.stats
    # Generations recorded by the router must equal cache misses.
    assert router.metrics.generations == stats.misses


def test_token_estimate_positive():
    assert estimate_tokens("") == 1
    assert estimate_tokens("a" * 40) == 10


def test_warm_prefills_cache():
    router, store = build_router()
    for c in make_population(2):
        store.upsert(c.facts)
    filled = router.warm("cust-00000", ["where is my order", "how do I get a refund"])
    assert filled == 2
    # Warmed queries now hit.
    assert router.query("cust-00000", "where is my order").was_cached
