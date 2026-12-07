"""HTTP surface: query routing, health, and cache metrics.

Deliberately thin -- the router does the work. The metrics endpoint exposes the
observability signals the spec asks for (hit rate by tier, token savings, drift
invalidations) so a Prometheus scrape or a dashboard can read them.
"""

from __future__ import annotations

from typing import Any

try:
    from fastapi import FastAPI
    from pydantic import BaseModel, Field, ConfigDict
except ImportError:  # keep the package importable without the server extra
    FastAPI = None  # type: ignore
    BaseModel = object  # type: ignore
    ConfigDict = dict
    def Field(**kwargs):
        return None

from ..app import Platform, build_platform


class QueryRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    customer_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,128}$")
    query: str = Field(min_length=1, max_length=4000)


def create_app(platform: Platform | None = None):
    if FastAPI is None:
        raise RuntimeError("install the 'server' extra: pip install fastapi uvicorn")

    platform = platform or build_platform()
    app = FastAPI(title="CDP Semantic Cache", version="0.1.0")

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "index": platform.vector_index_kind}

    @app.post("/query")
    def query(req: QueryRequest) -> dict[str, Any]:
        result = platform.router.query(req.customer_id, req.query)
        return {
            "response": result.response,
            "source": result.source,
            "similarity": round(result.similarity, 4),
            "latency_ms": round(result.latency_ms, 2),
            "cached": result.was_cached,
        }

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        stats = platform.cache.stats
        m = platform.router.metrics
        return {
            "lookups": stats.lookups,
            "hit_rate": round(stats.hit_rate, 4),
            "exact_hit_rate": round(stats.exact_hit_rate, 4),
            "semantic_hit_rate": round(stats.semantic_hit_rate, 4),
            "promotions": stats.promotions,
            "drift_invalidations": stats.drift_invalidations,
            "entries_dropped": stats.entries_dropped,
            "tokens_avoided": m.tokens_avoided,
            "savings_pct": round(m.savings_pct, 2),
            "vector_index": platform.vector_index_kind,
        }

    return app
