"""AWS Bedrock embedding backend (Titan Text Embeddings v2).

Same interface as the local backend, so the router, cache, and store never
learn which one they are talking to. Requires boto3 and AWS credentials; if
neither is present, construction fails loudly rather than silently degrading.
"""

from __future__ import annotations

import json
from typing import Sequence

import numpy as np

from .base import l2_normalize

# Titan v2 supports 256/512/1024; 1024 is the default and highest quality.
TITAN_V2 = "amazon.titan-embed-text-v2:0"


class BedrockEmbeddings:
    """Batches through the Bedrock InvokeModel API one document at a time.

    Titan's embedding endpoint accepts a single `inputText` per call, so a
    batch is a loop. Bedrock throttles per-account; `max_retries` covers the
    transient 429s rather than failing a whole cache-warming run.
    """

    def __init__(
        self,
        model_id: str = TITAN_V2,
        dim: int = 1024,
        region: str | None = None,
        max_retries: int = 5,
    ) -> None:
        import boto3  # imported here so the package works without boto3

        self.model_id = model_id
        self.dim = dim
        self.name = f"bedrock:{model_id}"
        self.max_retries = max_retries
        self._client = boto3.client("bedrock-runtime", region_name=region)

    def _embed_one(self, text: str) -> list[float]:
        from botocore.exceptions import ClientError

        body = json.dumps({"inputText": text, "dimensions": self.dim, "normalize": True})
        delay = 0.5
        for attempt in range(self.max_retries):
            try:
                response = self._client.invoke_model(modelId=self.model_id, body=body)
                return json.loads(response["body"].read())["embedding"]
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code", "")
                if code not in ("ThrottlingException", "TooManyRequestsException"):
                    raise
                if attempt == self.max_retries - 1:
                    raise
                import time

                time.sleep(delay)
                delay *= 2
        raise RuntimeError("unreachable")

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = [self._embed_one(text) for text in texts]
        return l2_normalize(np.asarray(vectors, dtype=np.float32))
