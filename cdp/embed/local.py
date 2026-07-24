"""Local sentence-transformers embeddings.

Runs offline once the model is cached, which is what makes the benchmark
numbers in this repo reproducible without AWS credentials.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .base import l2_normalize

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class LocalEmbeddings:
    """sentence-transformers backend. Lazily loads the model on first use."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None) -> None:
        self.model_name = model_name
        self.name = f"local:{model_name.split('/')[-1]}"
        self._device = device
        self._model = None
        self.dim = 384 if "MiniLM-L6" in model_name else 0

    def _load(self):
        if self._model is None:
            from .._ssl import use_system_certs

            # Only matters on the first download, when the model is fetched
            # from the Hugging Face hub over TLS.
            use_system_certs()

            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self._device)
            # Renamed in recent sentence-transformers; support both.
            probe = getattr(self._model, "get_embedding_dimension", None) or getattr(
                self._model, "get_sentence_embedding_dimension"
            )
            self.dim = int(probe())
        return self._model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        model = self._load()
        vectors = model.encode(
            list(texts),
            batch_size=64,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return l2_normalize(np.asarray(vectors, dtype=np.float32))
