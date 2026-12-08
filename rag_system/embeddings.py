"""Embedding backends. All of them return L2-normalised float32 matrices."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str], *, is_query: bool = False) -> np.ndarray: ...


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class HashingEmbedder:
    """Dependency-free baseline: hashed word and character-trigram features.

    It has no notion of meaning, so it is a useful lower bound in evals and lets
    the test suite run without downloading a model.
    """

    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _features(self, text: str) -> list[str]:
        words = re.findall(r"\w+", text.lower())
        grams = [w[i : i + 3] for w in words for i in range(max(1, len(w) - 2))]
        return words + grams

    def embed(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature in self._features(text):
                digest = hashlib.md5(feature.encode()).digest()
                index = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] % 2 else -1.0
                matrix[row, index] += sign
        return _normalise(matrix)


class SentenceTransformerEmbedder:
    """Dense embeddings from a sentence-transformers model (default: BGE small).

    BGE models expect an instruction prefix on queries but not on passages.
    """

    BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 64):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.batch_size = batch_size
        self.name = model_name
        self.query_prefix = self.BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    def embed(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        if is_query and self.query_prefix:
            texts = [self.query_prefix + t for t in texts]
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 500,
        )
        return np.asarray(vectors, dtype=np.float32)


class CachedEmbedder:
    """Wraps an embedder and caches passage embeddings on disk, keyed by content hash."""

    def __init__(self, inner: Embedder, cache_dir: str | Path = ".cache/embeddings"):
        self.inner = inner
        self.name = inner.name
        self.cache_dir = Path(cache_dir)

    def embed(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        if is_query:
            return self.inner.embed(texts, is_query=True)
        key = hashlib.sha256((self.name + "\x00" + "\x00".join(texts)).encode()).hexdigest()[:24]
        path = self.cache_dir / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', self.name)}-{key}.npy"
        if path.exists():
            return np.load(path)
        vectors = self.inner.embed(texts)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
        return vectors


def make_embedder(kind: str, cache: bool = True) -> Embedder:
    if kind == "hashing":
        return HashingEmbedder()
    model = {"st": "BAAI/bge-small-en-v1.5", "bge-small": "BAAI/bge-small-en-v1.5"}.get(kind, kind)
    embedder = SentenceTransformerEmbedder(model)
    return CachedEmbedder(embedder) if cache else embedder
