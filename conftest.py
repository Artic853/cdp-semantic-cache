"""Pytest config: default to the hermetic hashing backend for tests."""

import os

os.environ.setdefault("CDP_EMBEDDINGS", "hashing")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
