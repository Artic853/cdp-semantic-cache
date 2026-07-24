"""A/B cache-effectiveness merge gate.

Fails (non-zero exit) if the semantic cache stops earning its keep. Two checks:

  1. total hit rate >= floor -- the cache is doing its basic job.
  2. semantic uplift over exact-only >= floor -- the *vector tier* specifically
     is adding hits an exact cache would miss. Without this second check a
     change could quietly break L2 and still pass, because L1 alone clears a
     high total hit rate.

This is deliberately run in CI on the hashing backend: it is about the caching
*logic*, which must be deterministic, not about embedding quality.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cdp.app import build_platform
from cdp.llm import OfflineGenerator
from cdp.synthetic import make_population, make_workload


def measure(exact_only: bool, customers: int, queries: int, threshold: float) -> float:
    platform = build_platform(embeddings="hashing", similarity_threshold=threshold)
    platform.router.generator = OfflineGenerator(latency_ms=0.0)
    population = make_population(customers)
    for customer in population:
        platform.store.upsert(customer.facts)
    if exact_only:
        platform.cache.semantic.threshold = 1.01
    for customer_id, query in make_workload(population, queries):
        platform.router.query(customer_id, query)
    return platform.cache.stats.hit_rate


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--customers", type=int, default=100)
    parser.add_argument("--queries", type=int, default=2000)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--min-total-hit-rate", type=float, default=0.40)
    parser.add_argument("--min-semantic-uplift", type=float, default=0.03)
    args = parser.parse_args()

    exact = measure(True, args.customers, args.queries, args.threshold)
    hier = measure(False, args.customers, args.queries, args.threshold)
    uplift = hier - exact

    print(f"exact-only hit rate : {exact:.4f}")
    print(f"hierarchical hit rate: {hier:.4f}")
    print(f"semantic uplift      : {uplift:.4f}")
    print(f"gates: total>={args.min_total_hit_rate} uplift>={args.min_semantic_uplift}")

    ok = True
    if hier < args.min_total_hit_rate:
        print(f"FAIL: total hit rate {hier:.4f} < {args.min_total_hit_rate}")
        ok = False
    if uplift < args.min_semantic_uplift:
        print(f"FAIL: semantic uplift {uplift:.4f} < {args.min_semantic_uplift}")
        ok = False

    if ok:
        print("PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
