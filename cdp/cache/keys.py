"""Key layout for the cache tiers.

Every key is namespaced by customer id. This is a correctness requirement, not
tidiness: a semantic cache keyed only on the query text would happily serve
customer A's answer to customer B's near-identical question. The tenant id is
part of the identity of a cached answer.
"""

from __future__ import annotations

import hashlib
import re

_WS = re.compile(r"\s+")


def validate_customer_id(customer_id: str) -> str:
    """One Redis key segment and one literal RediSearch tag."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", customer_id):
        raise ValueError("invalid customer identifier")
    return customer_id


def normalize_query(query: str) -> str:
    """Canonical form for exact-match lookups.

    Casing and whitespace differences are not semantic, so folding them turns
    a chunk of would-be L2 vector searches into far cheaper L1 hash hits.
    """
    return _WS.sub(" ", query.strip().lower())


def exact_key(customer_id: str, query: str, namespace: str = "cdp") -> str:
    digest = hashlib.blake2b(
        f"{customer_id}\x00{normalize_query(query)}".encode("utf-8"), digest_size=16
    ).hexdigest()
    return f"{namespace}:l1:{validate_customer_id(customer_id)}:{digest}"


def semantic_key(customer_id: str, entry_id: str, namespace: str = "cdp") -> str:
    return f"{namespace}:l2:{validate_customer_id(customer_id)}:{entry_id}"


def semantic_index_key(customer_id: str, namespace: str = "cdp") -> str:
    """Sorted set of entry ids belonging to one customer's semantic cache."""
    return f"{namespace}:l2idx:{validate_customer_id(customer_id)}"


def centroid_key(customer_id: str, namespace: str = "cdp") -> str:
    return f"{namespace}:centroid:{validate_customer_id(customer_id)}"
