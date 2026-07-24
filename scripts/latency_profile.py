"""Where does cache-hit latency actually go?

The headline claim for semantic caching is usually a single-digit-millisecond
p99. That number is only meaningful once you say which stages it covers.

A semantic cache hit is three costs:

  1. embed the query          (CPU/GPU model forward pass)
  2. vector similarity search (the part people benchmark)
  3. fetch the cached payload (one Redis hash read)

Stage 1 dominates on CPU and has nothing to do with caching -- it is the price
of turning text into a vector at all. Reporting only stages 2+3 is defensible
when the embedding is produced on an accelerator or reused from an upstream
step, but it has to be stated. This script measures all three separately so
the claim can be made precisely instead of loosely.

Run:  python scripts/latency_profile.py
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from cdp.app import build_platform
from cdp.llm import OfflineGenerator
from cdp.synthetic import INTENTS, make_population, make_workload


def percentile(data: list[float], p: float) -> float:
    if not data:
        return 0.0
    ordered = sorted(data)
    return ordered[min(len(ordered) - 1, int(round((p / 100.0) * (len(ordered) - 1))))]


def report(name: str, samples: list[float]) -> None:
    print(
        f"{name:<26}"
        f"{statistics.mean(samples):>9.3f}"
        f"{percentile(samples, 50):>9.3f}"
        f"{percentile(samples, 95):>9.3f}"
        f"{percentile(samples, 99):>9.3f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--customers", type=int, default=100)
    parser.add_argument("--warm-queries", type=int, default=1500)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--embeddings", default=os.getenv("CDP_EMBEDDINGS", "local"))
    args = parser.parse_args()

    platform = build_platform(embeddings=args.embeddings)
    platform.router.generator = OfflineGenerator(latency_ms=0.0)

    population = make_population(args.customers)
    for customer in population:
        platform.store.upsert(customer.facts)

    # Warm the cache so the sampled queries are hits.
    warm = make_workload(population, args.warm_queries)
    for customer_id, query in warm:
        platform.router.query(customer_id, query)

    # Drift checks are disabled during sampling: they issue extra Redis reads
    # on every lookup and are a background concern, not part of hit latency.
    platform.cache.check_drift = False

    probes = [(c.customer_id, q) for c in population[:50] for q in INTENTS["order_status"]]
    embed_ms: list[float] = []
    search_ms: list[float] = []
    fetch_ms: list[float] = []
    total_ms: list[float] = []

    for i in range(args.samples):
        customer_id, query = probes[i % len(probes)]

        t0 = time.perf_counter()
        vec = platform.embedder.encode([query])[0]
        t1 = time.perf_counter()
        candidates = platform.cache.semantic.index.query(customer_id, vec, k=1)
        t2 = time.perf_counter()
        if candidates:
            platform.cache.semantic.client.hgetall(
                f"cdp:l2:{customer_id}:{candidates[0][0]}"
            )
        t3 = time.perf_counter()

        embed_ms.append((t1 - t0) * 1000)
        search_ms.append((t2 - t1) * 1000)
        fetch_ms.append((t3 - t2) * 1000)
        total_ms.append((t3 - t0) * 1000)

    # L1 path for comparison: hash key + one Redis read, no vector maths.
    l1_ms: list[float] = []
    for i in range(args.samples):
        customer_id, query = probes[i % len(probes)]
        t0 = time.perf_counter()
        platform.cache.exact.get(customer_id, query)
        l1_ms.append((time.perf_counter() - t0) * 1000)

    print(f"backend={platform.embedder.name} index={platform.vector_index_kind} "
          f"samples={args.samples}")
    print(f"redis={'real' if os.getenv('CDP_REDIS_URL') else 'fakeredis (in-process)'}")
    print()
    print(f"{'stage':<26}{'mean':>9}{'p50':>9}{'p95':>9}{'p99':>9}   (ms)")
    print("-" * 62)
    report("1. embed query", embed_ms)
    report("2. vector search", search_ms)
    report("3. fetch payload", fetch_ms)
    report("L2 total (1+2+3)", total_ms)
    print("-" * 62)
    report("L1 exact lookup", l1_ms)
    print()
    print(f"embedding is {100 * statistics.mean(embed_ms) / statistics.mean(total_ms):.1f}% "
          f"of L2 hit latency")
    print(f"cache-only p99 (stages 2+3): "
          f"{percentile([s + f for s, f in zip(search_ms, fetch_ms)], 99):.3f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
