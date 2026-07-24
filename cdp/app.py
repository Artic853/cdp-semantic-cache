"""Wire the whole platform together from environment configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass

from .cache import (
    DriftDetector,
    ExactCache,
    HierarchicalCache,
    RediSearchIndex,
    SemanticCache,
    get_redis,
    has_redisearch,
)
from .embed import get_backend
from .llm import get_generator
from .router import CacheAwareRouter
from .store import get_store


@dataclass
class Platform:
    embedder: object
    store: object
    cache: HierarchicalCache
    router: CacheAwareRouter
    redis: object
    drift: DriftDetector
    vector_index_kind: str


def build_platform(
    embeddings: str | None = None,
    generator: str | None = None,
    similarity_threshold: float | None = None,
    drift_cosine_threshold: float | None = None,
    drift_growth_threshold: float | None = None,
    ttl_s: int | None = None,
    check_drift: bool = True,
) -> Platform:
    embedder = get_backend(embeddings)
    # Force the model to load so `dim` is populated before the cache is sized.
    dim = getattr(embedder, "dim", 0) or embedder.encode(["probe"]).shape[1]

    store = get_store(embedder)
    redis = get_redis()

    threshold = (
        similarity_threshold
        if similarity_threshold is not None
        else float(os.getenv("CDP_SIMILARITY_THRESHOLD", "0.60"))
    )
    ttl = ttl_s if ttl_s is not None else int(os.getenv("CDP_CACHE_TTL_S", "3600"))

    index = None
    index_kind = "brute-force"
    if has_redisearch(redis):
        index = RediSearchIndex(redis, dim)
        index_kind = "redisearch-hnsw"

    exact = ExactCache(redis, ttl_s=ttl)
    semantic = SemanticCache(redis, dim=dim, threshold=threshold, ttl_s=ttl, index=index)
    drift = DriftDetector(
        redis,
        store,
        cosine_threshold=(
            drift_cosine_threshold
            if drift_cosine_threshold is not None
            else float(os.getenv("CDP_DRIFT_COSINE", "0.98"))
        ),
        growth_threshold=(
            drift_growth_threshold
            if drift_growth_threshold is not None
            else float(os.getenv("CDP_DRIFT_GROWTH", "0.25"))
        ),
    )
    cache = HierarchicalCache(exact, semantic, drift, check_drift=check_drift)
    router = CacheAwareRouter(embedder, store, cache, get_generator(generator))

    return Platform(
        embedder=embedder,
        store=store,
        cache=cache,
        router=router,
        redis=redis,
        drift=drift,
        vector_index_kind=index_kind,
    )
