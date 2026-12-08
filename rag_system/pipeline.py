"""Wire chunks, retrievers, rerankers and generation into one pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rag_system.chunking import Chunk
from rag_system.embeddings import Embedder
from rag_system.generate import generate_answer
from rag_system.llm import DEFAULT_MODEL
from rag_system.rerank import ClaudeReranker, CrossEncoderReranker, RerankingRetriever
from rag_system.retrievers import BM25Retriever, DenseRetriever, HybridRetriever, Retriever, ScoredChunk

CONFIGS = ("bm25", "dense", "hybrid", "hybrid+rerank", "hybrid+claude-rerank")


class RetrieverFactory:
    """Builds each retriever config, sharing the expensive pieces (embeddings, models)."""

    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder | None = None,
        client: Any = None,
        candidate_k: int = 20,
        fusion_k: int = 10,
    ):
        self.chunks = chunks
        self.embedder = embedder
        self.client = client
        self.candidate_k = candidate_k  # candidates handed to the reranker
        # Candidates each retriever contributes to fusion. Kept small on purpose: see
        # "What the evals showed" in the README.
        self.fusion_k = fusion_k
        self._cache: dict[str, Any] = {}

    def _get(self, key: str, build):
        if key not in self._cache:
            self._cache[key] = build()
        return self._cache[key]

    def build(self, config: str) -> Retriever:
        bm25 = lambda: self._get("bm25", lambda: BM25Retriever(self.chunks))  # noqa: E731
        dense = lambda: self._get("dense", lambda: DenseRetriever(self.chunks, self._require_embedder()))  # noqa: E731
        hybrid = lambda: self._get("hybrid", lambda: HybridRetriever([bm25(), dense()], candidate_k=self.fusion_k))  # noqa: E731
        if config == "bm25":
            return bm25()
        if config == "dense":
            return dense()
        if config == "hybrid":
            return hybrid()
        if config == "hybrid+rerank":
            reranker = self._get("cross-encoder", CrossEncoderReranker)
            return RerankingRetriever(hybrid(), reranker, self.candidate_k)
        if config == "hybrid+claude-rerank":
            if self.client is None:
                raise ValueError("hybrid+claude-rerank needs an Anthropic client")
            return RerankingRetriever(hybrid(), ClaudeReranker(self.client), self.candidate_k)
        raise ValueError(f"Unknown retriever config {config!r}; choose from {', '.join(CONFIGS)}")

    def _require_embedder(self) -> Embedder:
        if self.embedder is None:
            raise ValueError("This config needs an embedder")
        return self.embedder


def build_retriever(chunks: list[Chunk], config: str, embedder: Embedder | None = None, client: Any = None) -> Retriever:
    return RetrieverFactory(chunks, embedder, client).build(config)


@dataclass
class RAGResult:
    question: str
    answer: str
    citations: list[str]
    answerable: bool
    sources: list[ScoredChunk]


class RAGPipeline:
    def __init__(self, retriever: Retriever, client: Any, model: str = DEFAULT_MODEL, k: int = 5):
        self.retriever = retriever
        self.client = client
        self.model = model
        self.k = k

    def ask(self, question: str) -> RAGResult:
        sources = self.retriever.retrieve(question, self.k)
        answer = generate_answer(self.client, question, sources, model=self.model)
        return RAGResult(question, answer.answer, answer.citations, answer.answerable, sources)
