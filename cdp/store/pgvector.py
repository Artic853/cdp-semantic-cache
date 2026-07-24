"""PostgreSQL + pgvector customer store.

Schema and index choices worth knowing:

* One `customer_facts` table holds structured (orders) and unstructured
  (transcripts, tickets) facts in the same vector space, so a natural-language
  query hits both without a union across two indexes.
* HNSW over `vector_cosine_ops`. Embeddings are already L2-normalised, so
  cosine distance and inner product rank identically; cosine is kept because
  it makes the stored `1 - distance` score directly readable as a similarity.
* The `(customer_id)` btree exists because every search is scoped to one
  customer. Postgres will usually filter first and scan the small remainder,
  which beats an HNSW probe over the whole table at per-customer cardinality.
* `centroid` is computed with AVG over pgvector's vector type, pushing the
  drift computation into the database instead of shipping rows to Python.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..embed.base import l2_normalize
from ..models import CustomerFact, SearchHit

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS customer_facts (
    id          BIGSERIAL PRIMARY KEY,
    customer_id TEXT        NOT NULL,
    kind        TEXT        NOT NULL,
    body        TEXT        NOT NULL,
    ts          TIMESTAMPTZ NOT NULL DEFAULT now(),
    meta        JSONB       NOT NULL DEFAULT '{}'::jsonb,
    embedding   VECTOR(%(dim)s) NOT NULL
);

CREATE INDEX IF NOT EXISTS customer_facts_customer_idx
    ON customer_facts (customer_id);

CREATE INDEX IF NOT EXISTS customer_facts_embedding_idx
    ON customer_facts USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
"""


class PgVectorCustomerStore:
    """Requires a running Postgres with the pgvector extension available."""

    def __init__(self, dsn: str, embedder, ef_search: int = 40) -> None:
        import psycopg
        from pgvector.psycopg import register_vector

        self.embedder = embedder
        # Coerced to int at construction: this value is interpolated directly
        # into a SET statement (Postgres rejects bind parameters there), so it
        # must never be attacker-controlled text.
        self.ef_search = int(ef_search)
        self._conn = psycopg.connect(dsn, autocommit=True)
        with self._conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self._conn)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        dim = getattr(self.embedder, "dim", 0)
        if not dim:
            # Force a lazy model load so the column width is right.
            dim = self.embedder.encode(["dimension probe"]).shape[1]
        with self._conn.cursor() as cur:
            cur.execute(SCHEMA % {"dim": dim})
        self.dim = dim

    def upsert(self, facts: Sequence[CustomerFact]) -> None:
        if not facts:
            return
        import json

        vectors = self.embedder.encode([f.index_text() for f in facts])
        rows = [
            (f.customer_id, f.kind, f.text, json.dumps(f.meta), vectors[i])
            for i, f in enumerate(facts)
        ]
        with self._conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO customer_facts (customer_id, kind, body, meta, embedding)"
                " VALUES (%s, %s, %s, %s::jsonb, %s)",
                rows,
            )

    def search(self, customer_id: str, query_vec: np.ndarray, k: int = 5) -> list[SearchHit]:
        vec = l2_normalize(query_vec)[0]
        with self._conn.cursor() as cur:
            # Postgres does not accept bind parameters in SET, so the value is
            # interpolated -- it is an int coerced in __init__. SET LOCAL would
            # be a no-op here because the connection is autocommit (no
            # surrounding transaction), so this sets it for the session.
            cur.execute(f"SET hnsw.ef_search = {self.ef_search}")
            cur.execute(
                "SELECT customer_id, kind, body, EXTRACT(EPOCH FROM ts), meta,"
                "       1 - (embedding <=> %s) AS similarity"
                "  FROM customer_facts"
                " WHERE customer_id = %s"
                " ORDER BY embedding <=> %s"
                " LIMIT %s",
                (vec, customer_id, vec, k),
            )
            return [
                SearchHit(
                    fact=CustomerFact(
                        customer_id=row[0], kind=row[1], text=row[2], ts=float(row[3]), meta=row[4]
                    ),
                    score=float(row[5]),
                )
                for row in cur.fetchall()
            ]

    def centroid(self, customer_id: str) -> np.ndarray | None:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT AVG(embedding) FROM customer_facts WHERE customer_id = %s",
                (customer_id,),
            )
            row = cur.fetchone()
        if row is None or row[0] is None:
            return None
        # With the vector type registered, AVG() comes back as a pgvector
        # Vector object rather than a sequence of floats.
        value = row[0]
        if hasattr(value, "to_numpy"):
            value = value.to_numpy()
        return l2_normalize(np.asarray(value, dtype=np.float32))[0]

    def fact_count(self, customer_id: str) -> int:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM customer_facts WHERE customer_id = %s", (customer_id,)
            )
            return int(cur.fetchone()[0])

    def customer_ids(self) -> list[str]:
        with self._conn.cursor() as cur:
            cur.execute("SELECT DISTINCT customer_id FROM customer_facts ORDER BY 1")
            return [row[0] for row in cur.fetchall()]
