"""Cache benchmark: hit rates, latency, and token cost savings.

Runs the same workload through three configurations so the semantic tier is
measured against a fair baseline rather than against nothing:

  none        every query generates (the counterfactual)
  exact-only  L1 hash cache, no vector tier
  hierarchical L1 -> L2 semantic -> generation

The interesting number is not "hierarchical beats no cache" -- that is
trivially true. It is how much the semantic tier adds *over exact matching*,
which is what justifies the vector infrastructure.

Cache lookup latency is measured separately from generation latency, because
the generator here is a simulated 420ms stand-in. Mixing the two would let an
arbitrary constant dominate the percentiles and make them meaningless.

Run:  python scripts/benchmark.py --customers 200 --queries 4000
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cdp.app import build_platform
from cdp.llm import OfflineGenerator
from cdp.synthetic import make_population, make_workload


def percentile(data: list[float], p: float) -> float:
    if not data:
        return 0.0
    ordered = sorted(data)
    idx = min(len(ordered) - 1, int(round((p / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def run_config(
    label: str,
    workload: list[tuple[str, str]],
    population,
    embeddings: str,
    threshold: float,
    exact_only: bool = False,
    no_cache: bool = False,
    gen_latency_ms: float = 0.0,
) -> dict:
    platform = build_platform(embeddings=embeddings, similarity_threshold=threshold)
    platform.router.generator = OfflineGenerator(latency_ms=gen_latency_ms)

    load_start = time.perf_counter()
    for customer in population:
        platform.store.upsert(customer.facts)
    load_s = time.perf_counter() - load_start

    if exact_only:
        # Threshold above 1.0 is unreachable for cosine, so L2 never fires.
        platform.cache.semantic.threshold = 1.01
    if no_cache:
        platform.cache.exact.get = lambda *a, **k: None
        platform.cache.semantic.get = lambda *a, **k: None

    lookup_ms: list[float] = []
    start = time.perf_counter()
    for customer_id, query in workload:
        t0 = time.perf_counter()
        result = platform.router.query(customer_id, query)
        if result.was_cached:
            lookup_ms.append((time.perf_counter() - t0) * 1000.0)
    wall_s = time.perf_counter() - start

    stats = platform.cache.stats
    metrics = platform.router.metrics
    return {
        "config": label,
        "queries": len(workload),
        "load_s": round(load_s, 2),
        "wall_s": round(wall_s, 2),
        "qps": round(len(workload) / wall_s, 1) if wall_s else 0.0,
        "exact_hit_rate": round(stats.exact_hit_rate, 4),
        "semantic_hit_rate": round(stats.semantic_hit_rate, 4),
        "hit_rate": round(stats.hit_rate, 4),
        "generations": metrics.generations,
        "cache_lookup_p50_ms": round(percentile(lookup_ms, 50), 3),
        "cache_lookup_p95_ms": round(percentile(lookup_ms, 95), 3),
        "cache_lookup_p99_ms": round(percentile(lookup_ms, 99), 3),
        "cache_lookup_mean_ms": round(statistics.mean(lookup_ms), 3) if lookup_ms else 0.0,
        "tokens_generated": metrics.tokens_generated,
        "tokens_avoided": metrics.tokens_avoided,
        "actual_cost_usd": round(metrics.actual_cost_usd, 6),
        "baseline_cost_usd": round(metrics.baseline_cost_usd, 6),
        "savings_pct": round(metrics.savings_pct, 2),
        "drift_invalidations": stats.drift_invalidations,
        "entries_dropped": stats.entries_dropped,
        "vector_index": platform.vector_index_kind,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--customers", type=int, default=200)
    parser.add_argument("--queries", type=int, default=4000)
    parser.add_argument("--embeddings", default=os.getenv("CDP_EMBEDDINGS", "local"))
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--gen-latency-ms", type=float, default=0.0,
                        help="simulated LLM latency; 0 keeps the run fast")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    population = make_population(args.customers)
    workload = make_workload(population, args.queries)

    print(f"customers={args.customers} queries={args.queries} "
          f"embeddings={args.embeddings} threshold={args.threshold}")
    print()

    rows = [
        run_config("none", workload, population, args.embeddings, args.threshold,
                   no_cache=True, gen_latency_ms=args.gen_latency_ms),
        run_config("exact-only", workload, population, args.embeddings, args.threshold,
                   exact_only=True, gen_latency_ms=args.gen_latency_ms),
        run_config("hierarchical", workload, population, args.embeddings, args.threshold,
                   gen_latency_ms=args.gen_latency_ms),
    ]

    header = f"{'config':<14}{'hit%':>7}{'L1%':>7}{'L2%':>7}{'gens':>8}{'p99_ms':>9}{'save%':>8}"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['config']:<14}"
            f"{100 * row['hit_rate']:>7.1f}"
            f"{100 * row['exact_hit_rate']:>7.1f}"
            f"{100 * row['semantic_hit_rate']:>7.1f}"
            f"{row['generations']:>8}"
            f"{row['cache_lookup_p99_ms']:>9.2f}"
            f"{row['savings_pct']:>8.1f}"
        )

    exact_row = next(r for r in rows if r["config"] == "exact-only")
    hier_row = next(r for r in rows if r["config"] == "hierarchical")
    delta = hier_row["hit_rate"] - exact_row["hit_rate"]
    avoided = exact_row["generations"] - hier_row["generations"]

    print()
    print(f"semantic tier adds {100 * delta:.1f} pts of hit rate over exact matching")
    print(f"  -> {avoided} additional LLM calls avoided across {args.queries} queries")
    print(f"  -> {hier_row['tokens_avoided']:,} tokens not generated")
    print(f"  -> cache lookup p50/p95/p99 = "
          f"{hier_row['cache_lookup_p50_ms']:.2f}/"
          f"{hier_row['cache_lookup_p95_ms']:.2f}/"
          f"{hier_row['cache_lookup_p99_ms']:.2f} ms")
    print(f"  -> vector index: {hier_row['vector_index']}")
    print(f"  -> drift invalidations: {hier_row['drift_invalidations']}")

    if args.json_out:
        parent = os.path.dirname(os.path.abspath(args.json_out))
        os.makedirs(parent, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump({"args": vars(args), "results": rows}, fh, indent=2)
        print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
