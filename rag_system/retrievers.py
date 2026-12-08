"""Dense, sparse (BM25), and hybrid retrievers behind one interface."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from rag_system.chunking import Chunk
from rag_system.embeddings import Embedder

STOPWORDS = frozenset(
    "a an and are as at be but by can do does for from how i if in is it its my of on or "
    "the to was what when where which who why will with you your".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS]


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float
    source: str


class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, k: int = 5) -> list[ScoredChunk]: ...


class DenseRetriever:
    """Exact cosine search over normalised embeddings (fine up to ~1M chunks)."""

    def __init__(self, chunks: list[Chunk], embedder: Embedder):
        self.chunks = chunks
        self.embedder = embedder
        self.name = f"dense[{embedder.name}]"
        self.matrix = embedder.embed([c.render() for c in chunks])

    def retrieve(self, query: str, k: int = 5) -> list[ScoredChunk]:
        query_vec = self.embedder.embed([query], is_query=True)[0]
        scores = self.matrix @ query_vec
        k = min(k, len(self.chunks))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [ScoredChunk(self.chunks[i], float(scores[i]), self.name) for i in top]


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.name = "bm25"
        self.bm25 = BM25Okapi([tokenize(c.render()) or ["_"] for c in chunks])

    def retrieve(self, query: str, k: int = 5) -> list[ScoredChunk]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)[:k]
        # Drop chunks that share no term with the query: an arbitrary order of
        # zero-score chunks would add noise to rank fusion.
        return [ScoredChunk(self.chunks[i], float(scores[i]), self.name) for i in order if scores[i] > 0]


def reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = 60, weights: list[float] | None = None
) -> list[tuple[str, float]]:
    """Fuse ranked id lists: score(d) = sum_i w_i / (k + rank_i(d)), rank starting at 1.

    RRF only uses ranks, so it needs no score calibration between BM25 and
    cosine similarity, which live on very different scales.
    """
    weights = weights or [1.0] * len(rankings)
    fused: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + weight / (k + rank)
    return sorted(fused.items(), key=lambda kv: kv[1], reverse=True)


class HybridRetriever:
    def __init__(
        self,
        retrievers: list[Retriever],
        candidate_k: int = 30,
        rrf_k: int = 60,
        weights: list[float] | None = None,
    ):
        self.retrievers = retrievers
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.weights = weights
        self.name = "hybrid(" + "+".join(r.name for r in retrievers) + ")"

    def retrieve(self, query: str, k: int = 5) -> list[ScoredChunk]:
        by_id: dict[str, Chunk] = {}
        rankings: list[list[str]] = []
        for retriever in self.retrievers:
            results = retriever.retrieve(query, self.candidate_k)
            rankings.append([r.chunk.id for r in results])
            by_id.update({r.chunk.id: r.chunk for r in results})
        fused = reciprocal_rank_fusion(rankings, self.rrf_k, self.weights)[:k]
        return [ScoredChunk(by_id[cid], score, self.name) for cid, score in fused]
