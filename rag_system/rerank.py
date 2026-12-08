"""Second-stage rerankers: score (query, passage) pairs jointly instead of independently."""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, Field

from rag_system.llm import DEFAULT_MODEL, structured_call
from rag_system.retrievers import Retriever, ScoredChunk


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int) -> list[ScoredChunk]: ...


class CrossEncoderReranker:
    """A cross-encoder reads the query and passage together, so it catches
    relevance that bi-encoder similarity misses. Slower, so only top candidates go through it."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)
        self.name = f"cross-encoder[{model_name.split('/')[-1]}]"

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int) -> list[ScoredChunk]:
        if not candidates:
            return []
        scores = self.model.predict([(query, c.chunk.render()) for c in candidates])
        ranked = sorted(zip(candidates, scores), key=lambda pair: float(pair[1]), reverse=True)
        return [ScoredChunk(c.chunk, float(s), self.name) for c, s in ranked[:top_k]]


class PassageGrade(BaseModel):
    passage_id: str
    relevance: int = Field(description="0 = unrelated, 1 = on topic, 2 = partially answers, 3 = fully answers")


class PassageGrades(BaseModel):
    grades: list[PassageGrade]


RERANK_SYSTEM = (
    "You grade search results. For each passage, judge how well it answers the query, "
    "using only what the passage says. Grade every passage exactly once."
)


class ClaudeReranker:
    """LLM-as-reranker: one call grades all candidates (listwise), ties keep retriever order."""

    def __init__(self, client: Any, model: str = DEFAULT_MODEL, effort: str = "low"):
        self.client = client
        self.model = model
        self.effort = effort
        self.name = f"claude-rerank[{model}]"

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int) -> list[ScoredChunk]:
        if not candidates:
            return []
        passages = "\n\n".join(
            f'<passage id="{c.chunk.id}">\n{c.chunk.render()}\n</passage>' for c in candidates
        )
        grades = structured_call(
            self.client,
            system=RERANK_SYSTEM,
            prompt=f"<query>{query}</query>\n\n{passages}",
            schema=PassageGrades,
            model=self.model,
            effort=self.effort,
        )
        relevance = {g.passage_id: g.relevance for g in grades.grades}
        order = sorted(
            range(len(candidates)),
            key=lambda i: (-relevance.get(candidates[i].chunk.id, 0), i),
        )
        return [
            ScoredChunk(candidates[i].chunk, float(relevance.get(candidates[i].chunk.id, 0)), self.name)
            for i in order[:top_k]
        ]


class RerankingRetriever:
    """Retrieve ``candidate_k`` cheaply, then rerank down to ``k``."""

    def __init__(self, base: Retriever, reranker: Reranker, candidate_k: int = 20):
        self.base = base
        self.reranker = reranker
        self.candidate_k = candidate_k
        self.name = f"{base.name} -> {reranker.name}"

    def retrieve(self, query: str, k: int = 5) -> list[ScoredChunk]:
        candidates = self.base.retrieve(query, max(k, self.candidate_k))
        return self.reranker.rerank(query, candidates, k)
