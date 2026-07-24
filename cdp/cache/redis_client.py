"""Redis connection helper.

Returns a real Redis client when CDP_REDIS_URL points at one, otherwise a
fakeredis instance so tests and benchmarks run with no server. The fake speaks
the same protocol for hashes and sorted sets, but it does NOT implement the
RediSearch module -- see semantic.py for how vector search degrades.
"""

from __future__ import annotations

import os


def get_redis(url: str | None = None, decode_responses: bool = False):
    url = url or os.getenv("CDP_REDIS_URL")
    if url:
        import redis

        client = redis.Redis.from_url(url, decode_responses=decode_responses)
        client.ping()
        return client

    import fakeredis

    return fakeredis.FakeRedis(decode_responses=decode_responses)


def has_redisearch(client) -> bool:
    """True when the server exposes the RediSearch module (FT.* commands)."""
    try:
        modules = client.module_list()
    except Exception:
        return False
    names = {
        (m.get(b"name") or m.get("name") or b"")
        if isinstance(m, dict)
        else b""
        for m in modules
    }
    normalized = {n.decode() if isinstance(n, bytes) else str(n) for n in names}
    return any(n.lower() in ("search", "searchlight") for n in normalized)
