"""Synthetic customer profiles and query workloads.

The workload generator is the part of this repo that determines whether the
benchmark numbers mean anything, so its assumptions are stated explicitly:

* Real query traffic is Zipf-distributed over intents -- a few questions
  ("where is my order") dominate. `zipf_s` controls that skew.
* Each intent has several natural phrasings. Repeats of the *same* phrasing
  are what L1 catches; different phrasings of the same intent are what L2 is
  supposed to catch. Keeping those two populations separate is what lets the
  benchmark attribute hits to the right tier.
* `unique_rate` injects genuinely novel queries that should miss both tiers.
  Without them the hit rate would be an artifact of a closed question set.

A benchmark that only replayed exact repeats would report a ~99% hit rate and
prove nothing about semantic caching.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .models import CustomerFact

FIRST_NAMES = ["Ana", "Ben", "Chen", "Dara", "Eli", "Farah", "Gus", "Hina", "Ivan", "Jo"]
PRODUCTS = [
    "noise-cancelling headphones",
    "espresso machine",
    "running shoes",
    "standing desk",
    "mechanical keyboard",
    "air purifier",
    "smartwatch",
    "camera lens",
]
CITIES = ["Austin", "Berlin", "Chennai", "Denver", "Edinburgh", "Fukuoka"]
ISSUES = [
    "package arrived damaged",
    "charged twice for one order",
    "return label never arrived",
    "item shipped to the wrong address",
    "warranty claim was rejected",
    "subscription renewed unexpectedly",
]

# intent -> phrasings. Phrasings within an intent are near-synonyms; that is
# precisely the population the semantic tier is meant to collapse.
INTENTS: dict[str, list[str]] = {
    "order_status": [
        "where is my order",
        "what's the status of my most recent order",
        "has my order shipped yet",
        "when will my package arrive",
        "track my latest purchase",
    ],
    "refund": [
        "how do I get a refund",
        "can I return this item for my money back",
        "what is the refund process",
        "I want my money back on this order",
    ],
    "billing": [
        "why was I charged twice",
        "there is a duplicate charge on my card",
        "explain the extra charge on my bill",
        "I see an unexpected payment",
    ],
    "warranty": [
        "is this still under warranty",
        "does my warranty cover this damage",
        "how long is the warranty period",
    ],
    "preferences": [
        "what products do I usually buy",
        "show my purchase preferences",
        "what are my favourite categories",
    ],
    "support_history": [
        "what did I contact support about last time",
        "summarise my recent support tickets",
        "what issues have I reported",
    ],
}


@dataclass
class SyntheticCustomer:
    customer_id: str
    facts: list[CustomerFact]


def make_customer(customer_id: str, rng: random.Random, n_orders: int = 4,
                  n_transcripts: int = 2, n_tickets: int = 2) -> SyntheticCustomer:
    name = rng.choice(FIRST_NAMES)
    city = rng.choice(CITIES)
    facts: list[CustomerFact] = [
        CustomerFact(
            customer_id=customer_id,
            kind="profile",
            text=f"{name} is a customer based in {city} on the annual plan.",
        )
    ]

    for _ in range(n_orders):
        product = rng.choice(PRODUCTS)
        amount = round(rng.uniform(29, 899), 2)
        status = rng.choice(["delivered", "in transit", "processing", "returned"])
        facts.append(
            CustomerFact(
                customer_id=customer_id,
                kind="order",
                text=(
                    f"Order for {product}, ${amount}, status {status}, "
                    f"shipped to {city}."
                ),
                meta={"product": product, "amount": amount, "status": status},
            )
        )

    for _ in range(n_transcripts):
        issue = rng.choice(ISSUES)
        facts.append(
            CustomerFact(
                customer_id=customer_id,
                kind="transcript",
                text=(
                    f"Call transcript: customer reported that the {issue}. "
                    f"Agent offered a replacement and apologised for the delay."
                ),
                meta={"issue": issue},
            )
        )

    for _ in range(n_tickets):
        issue = rng.choice(ISSUES)
        facts.append(
            CustomerFact(
                customer_id=customer_id,
                kind="ticket",
                text=f"Support ticket: {issue}. Resolved after two business days.",
                meta={"issue": issue},
            )
        )

    facts.append(
        CustomerFact(
            customer_id=customer_id,
            kind="preference",
            text=f"Prefers email contact and frequently buys {rng.choice(PRODUCTS)}.",
        )
    )
    return SyntheticCustomer(customer_id=customer_id, facts=facts)


def make_population(n_customers: int, seed: int = 7) -> list[SyntheticCustomer]:
    rng = random.Random(seed)
    return [make_customer(f"cust-{i:05d}", rng) for i in range(n_customers)]


def _zipf_weights(n: int, s: float) -> list[float]:
    raw = [1.0 / ((i + 1) ** s) for i in range(n)]
    total = sum(raw)
    return [w / total for w in raw]


def make_workload(
    customers: list[SyntheticCustomer],
    n_queries: int,
    seed: int = 11,
    zipf_s: float = 1.1,
    unique_rate: float = 0.10,
    repeat_phrasing_rate: float = 0.45,
) -> list[tuple[str, str]]:
    """Return (customer_id, query) pairs.

    `repeat_phrasing_rate` is the share of queries that reuse the exact
    phrasing already seen for that customer+intent -- the L1 population. The
    remainder pick a different phrasing of the same intent, which only L2 can
    catch.
    """
    rng = random.Random(seed)
    cust_weights = _zipf_weights(len(customers), zipf_s)
    intents = list(INTENTS)
    intent_weights = _zipf_weights(len(intents), zipf_s)

    seen: dict[tuple[str, str], str] = {}
    workload: list[tuple[str, str]] = []

    for i in range(n_queries):
        customer = rng.choices(customers, weights=cust_weights, k=1)[0]
        cid = customer.customer_id

        if rng.random() < unique_rate:
            # Genuinely novel question -- should miss both tiers.
            product = rng.choice(PRODUCTS)
            workload.append(
                (cid, f"tell me about my {product} purchase reference {i}-{rng.randint(0, 10**6)}")
            )
            continue

        intent = rng.choices(intents, weights=intent_weights, k=1)[0]
        phrasings = INTENTS[intent]
        key = (cid, intent)

        if key in seen and rng.random() < repeat_phrasing_rate:
            workload.append((cid, seen[key]))
        else:
            phrasing = rng.choice(phrasings)
            seen.setdefault(key, phrasing)
            workload.append((cid, phrasing))

    return workload


def make_drift_facts(customer_id: str, rng: random.Random, n: int = 6,
                     topic: str = "fraud") -> list[CustomerFact]:
    """Facts that move a customer's centroid into new territory.

    Used to demonstrate that drift detection fires on a genuine change of
    subject rather than on ordinary activity.
    """
    templates = {
        "fraud": (
            "Fraud alert: unrecognised transaction of ${amt} flagged on the account "
            "and the card was frozen pending investigation."
        ),
        "churn": (
            "Retention call: customer stated they intend to cancel and asked about "
            "closing the account and exporting their data."
        ),
    }
    template = templates.get(topic, templates["fraud"])
    return [
        CustomerFact(
            customer_id=customer_id,
            kind="ticket",
            text=template.format(amt=round(rng.uniform(50, 2000), 2)),
            meta={"synthetic_drift": topic},
        )
        for _ in range(n)
    ]
