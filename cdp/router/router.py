"""Cache-aware query router.

    L1 exact hash -> L2 semantic vector -> pgvector retrieval -> LLM generation

The embedding is computed once per query and reused for both the L2 lookup and
the retrieval step. That matters: on an L2 hit the embedding is the entire cost
of the request, so computing it twice would double the price of the fast path.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..cache.hierarchical import HierarchicalCache
from ..llm import Generation, Generator
from ..models import RouteResult


@dataclass
class RouterMetrics:
    """Aggregates what the router did, including the counterfactual cost.

    `baseline_cost_usd` is the cost this workload *would* have incurred with no
    cache: every request generating. Savings is the difference. Tracking the
    counterfactual explicitly is the only way to state a savings number that
    survives scrutiny.
    """

    latencies_ms: list[float] = field(default_factory=list)
    cached_latencies_ms: list[float] = field(default_factory=list)
    generated_latencies_ms: list[float] = field(default_factory=list)
    actual_cost_usd: float = 0.0
    baseline_cost_usd: float = 0.0
    tokens_generated: int = 0
    tokens_avoided: int = 0
    generations: int = 0

    def record(self, result: RouteResult, generation: Generation | None,
               avg_gen: Generation | None) -> None:
        self.latencies_ms.append(result.latency_ms)
        if generation is not None:
            self.generated_latencies_ms.append(result.latency_ms)
            self.generations += 1
            self.actual_cost_usd += generation.cost_usd()
            self.baseline_cost_usd += generation.cost_usd()
            self.tokens_generated += generation.prompt_tokens + generation.completion_tokens
        else:
            self.cached_latencies_ms.append(result.latency_ms)
            if avg_gen is not None:
                # A cache hit avoids one generation; price it at the running
                # average of the generations actually observed.
                self.baseline_cost_usd += avg_gen.cost_usd()
                self.tokens_avoided += avg_gen.prompt_tokens + avg_gen.completion_tokens

    @property
    def savings_usd(self) -> float:
        return self.baseline_cost_usd - self.actual_cost_usd

    @property
    def savings_pct(self) -> float:
        return (
            100.0 * self.savings_usd / self.baseline_cost_usd if self.baseline_cost_usd else 0.0
        )

    def percentile(self, p: float, which: str = "all") -> float:
        data = {
            "all": self.latencies_ms,
            "cached": self.cached_latencies_ms,
            "generated": self.generated_latencies_ms,
        }[which]
        if not data:
            return 0.0
        ordered = sorted(data)
        idx = min(len(ordered) - 1, int(round((p / 100.0) * (len(ordered) - 1))))
        return ordered[idx]


class CacheAwareRouter:
    def __init__(
        self,
        embedder,
        store,
        cache: HierarchicalCache,
        generator: Generator,
        top_k: int = 5,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.cache = cache
        self.generator = generator
        self.top_k = top_k
        self.metrics = RouterMetrics()
        self._gen_prompt_tokens = 0
        self._gen_completion_tokens = 0
        self._gen_model = getattr(generator, "model", "offline-sim")

    def _average_generation(self) -> Generation | None:
        n = self.metrics.generations
        if n == 0:
            return None
        return Generation(
            text="",
            prompt_tokens=self._gen_prompt_tokens // n,
            completion_tokens=self._gen_completion_tokens // n,
            model=self._gen_model,
        )

    def query(self, customer_id: str, query: str) -> RouteResult:
        start = time.perf_counter()

        # One embedding, used by both the L2 lookup and retrieval.
        query_vec = self.embedder.encode([query])[0]

        hit = self.cache.get(customer_id, query, query_vec)
        if hit is not None:
            elapsed = (time.perf_counter() - start) * 1000.0
            result = RouteResult(
                query=query,
                customer_id=customer_id,
                response=hit.response,
                source=hit.tier,
                latency_ms=elapsed,
                similarity=hit.score,
            )
            self.metrics.record(result, None, self._average_generation())
            return result

        retrieved = self.store.search(customer_id, query_vec, k=self.top_k)
        generation = self.generator.generate(query, retrieved)
        self.cache.put(customer_id, query, query_vec, generation.text)

        elapsed = (time.perf_counter() - start) * 1000.0
        self._gen_prompt_tokens += generation.prompt_tokens
        self._gen_completion_tokens += generation.completion_tokens
        result = RouteResult(
            query=query,
            customer_id=customer_id,
            response=generation.text,
            source="generated",
            latency_ms=elapsed,
            similarity=retrieved[0].score if retrieved else 0.0,
            prompt_tokens=generation.prompt_tokens,
            completion_tokens=generation.completion_tokens,
            retrieved=retrieved,
        )
        self.metrics.record(result, generation, None)
        return result

    def warm(self, customer_id: str, queries: list[str]) -> int:
        """Pre-generate answers for a customer's likely questions.

        Used by the off-peak batch warming job: pay for these generations when
        capacity is cheap so the interactive path hits cache.
        """
        filled = 0
        for query in queries:
            if self.query(customer_id, query).source == "generated":
                filled += 1
        return filled
