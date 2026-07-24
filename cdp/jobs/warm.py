"""Cache warming: pre-generate answers for high-value customers off-peak.

The economic argument: a generation done at 02:00 on spot GPU and served from
cache at 14:00 costs a fraction of the same generation done inline at 14:00,
and it removes that latency from the interactive path entirely. This job is the
batch half of that trade.

`--segment` selects who to warm. In this offline build the segments are derived
from the synthetic population; in production they come from a query against the
customer store (e.g. top-decile lifetime value, or accounts with an open
ticket). The common questions warmed are the head of the intent distribution --
the same Zipf head the benchmark models -- because those are what recur.

Run:  python -m cdp.jobs.warm --segment high-value --customers 100
"""

from __future__ import annotations

import argparse
import os
import sys

from ..app import build_platform
from ..synthetic import INTENTS, make_population

# The head questions worth pre-answering: one canonical phrasing per intent.
WARM_QUERIES = [phrasings[0] for phrasings in INTENTS.values()]


def select_segment(population, segment: str) -> list:
    """Pick which customers to warm.

    Offline stand-in for a store query. "high-value" takes the Zipf head (the
    low-numbered ids the workload weights most heavily), which is exactly the
    traffic the cache most benefits from warming.
    """
    if segment == "high-value":
        return population[: max(1, len(population) // 5)]
    if segment == "all":
        return population
    raise ValueError(f"unknown segment: {segment!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segment", default="high-value")
    parser.add_argument("--customers", type=int, default=100)
    parser.add_argument("--embeddings", default=os.getenv("CDP_EMBEDDINGS", "local"))
    args = parser.parse_args(argv)

    platform = build_platform(embeddings=args.embeddings)
    population = make_population(args.customers)
    for customer in population:
        platform.store.upsert(customer.facts)

    segment = select_segment(population, args.segment)
    filled = 0
    for customer in segment:
        filled += platform.router.warm(customer.customer_id, WARM_QUERIES)

    stats = platform.cache.stats
    print(
        f"warmed segment={args.segment} customers={len(segment)} "
        f"queries={len(segment) * len(WARM_QUERIES)} generated={filled} "
        f"cache_entries~={filled}"
    )
    print(f"tokens spent warming: {platform.router.metrics.tokens_generated:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
