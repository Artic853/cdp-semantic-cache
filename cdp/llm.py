"""Generation backends and token-cost accounting.

The offline generator is what makes the cost-savings benchmark runnable with
no credentials. It does not pretend to produce good answers -- it produces
*accountable* ones: a deterministic response plus honest token counts and a
simulated service latency, which is all the cache-economics measurement needs.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from typing import Protocol, Sequence

from .models import SearchHit

# USD per 1M tokens. Bedrock on-demand, us-east-1.
PRICING = {
    "anthropic.claude-3-5-haiku-20241022-v1:0": {"input": 0.80, "output": 4.00},
    "anthropic.claude-sonnet-4-5-20250929-v1:0": {"input": 3.00, "output": 15.00},
    "offline-sim": {"input": 0.80, "output": 4.00},  # priced as Haiku for comparability
}


@dataclass
class Generation:
    text: str
    prompt_tokens: int
    completion_tokens: int
    model: str

    def cost_usd(self) -> float:
        rates = PRICING.get(self.model, PRICING["offline-sim"])
        return (
            self.prompt_tokens * rates["input"] + self.completion_tokens * rates["output"]
        ) / 1_000_000


class Generator(Protocol):
    model: str

    def generate(self, query: str, context: Sequence[SearchHit]) -> Generation: ...


def build_prompt(query: str, context: Sequence[SearchHit]) -> str:
    lines = ["Customer context:"]
    lines += [f"- ({hit.fact.kind}) {hit.fact.text}" for hit in context]
    lines += ["", f"Question: {query}", "", "Answer using only the context above."]
    return "\n".join(lines)


def estimate_tokens(text: str) -> int:
    """~4 characters per token. Close enough for cost comparison.

    This is an approximation, not a tokenizer. It is applied identically to
    the cached and uncached arms of the benchmark, so the *ratio* -- which is
    what the savings number reports -- is unaffected by the error.
    """
    return max(1, len(text) // 4)


class OfflineGenerator:
    """Deterministic stand-in used by tests and the offline benchmark."""

    def __init__(self, latency_ms: float = 420.0, model: str = "offline-sim") -> None:
        self.latency_ms = latency_ms
        self.model = model

    def generate(self, query: str, context: Sequence[SearchHit]) -> Generation:
        prompt = build_prompt(query, context)
        if self.latency_ms > 0:
            time.sleep(self.latency_ms / 1000.0)
        seed = hashlib.blake2b(prompt.encode("utf-8"), digest_size=8).hexdigest()
        top = context[0].fact.text if context else "no matching customer records"
        text = f"Based on the customer's records: {top} (ref {seed})"
        return Generation(
            text=text,
            prompt_tokens=estimate_tokens(prompt),
            completion_tokens=estimate_tokens(text),
            model=self.model,
        )


class BedrockGenerator:
    """Claude on Bedrock via the Messages API."""

    def __init__(self, model: str | None = None, region: str | None = None,
                 max_tokens: int = 512) -> None:
        import boto3

        self.model = model or os.getenv(
            "CDP_BEDROCK_MODEL", "anthropic.claude-3-5-haiku-20241022-v1:0"
        )
        self.max_tokens = max_tokens
        self._client = boto3.client("bedrock-runtime", region_name=region)

    def generate(self, query: str, context: Sequence[SearchHit]) -> Generation:
        prompt = build_prompt(query, context)
        body = json.dumps(
            {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": self.max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            }
        )
        response = self._client.invoke_model(modelId=self.model, body=body)
        payload = json.loads(response["body"].read())
        text = "".join(block.get("text", "") for block in payload.get("content", []))
        usage = payload.get("usage", {})
        return Generation(
            text=text,
            prompt_tokens=int(usage.get("input_tokens", estimate_tokens(prompt))),
            completion_tokens=int(usage.get("output_tokens", estimate_tokens(text))),
            model=self.model,
        )


def get_generator(kind: str | None = None) -> Generator:
    kind = (kind or os.getenv("CDP_GENERATOR") or "offline").lower()
    if kind == "offline":
        return OfflineGenerator()
    if kind == "bedrock":
        return BedrockGenerator(region=os.getenv("AWS_REGION"))
    raise ValueError(f"unknown generator: {kind!r}")
