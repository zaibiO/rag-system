"""Retrieval metrics (hit rate, recall, MRR, nDCG) and an LLM-judged generation eval."""

from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from rag_system.llm import DEFAULT_MODEL, structured_call
from rag_system.retrievers import Retriever, ScoredChunk

if TYPE_CHECKING:
    from rag_system.pipeline import RAGPipeline


@dataclass(frozen=True)
class EvalQuery:
    id: str
    question: str
    relevant_doc_ids: frozenset[str]
    reference_answer: str | None = None


# --- metrics on a ranked list of document ids -------------------------------------------


def doc_ranking(results: list[ScoredChunk]) -> list[str]:
    """Collapse a chunk ranking into a document ranking (first occurrence wins)."""
    seen: dict[str, None] = {}
    for r in results:
        seen.setdefault(r.chunk.doc_id, None)
    return list(seen)


def hit_at_k(ranked: list[str], relevant: frozenset[str], k: int) -> float:
    return 1.0 if any(d in relevant for d in ranked[:k]) else 0.0


def recall_at_k(ranked: list[str], relevant: frozenset[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0


def mrr_at_k(ranked: list[str], relevant: frozenset[str], k: int) -> float:
    for rank, doc in enumerate(ranked[:k], start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: frozenset[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


# --- retrieval eval ------------------------------------------------------------------


@dataclass
class RetrievalReport:
    name: str
    metrics: dict[str, float]
    latency_ms_p50: float
    failures: list[dict] = field(default_factory=list)


def evaluate_retriever(
    retriever: Retriever, queries: list[EvalQuery], ks: tuple[int, ...] = (1, 3, 5, 10)
) -> RetrievalReport:
    max_k = max(ks)
    sums: dict[str, float] = {}
    latencies: list[float] = []
    failures: list[dict] = []
    for q in queries:
        start = time.perf_counter()
        # Ask for extra chunks so that, after collapsing to documents, max_k docs remain.
        results = retriever.retrieve(q.question, k=max_k * 3)
        latencies.append((time.perf_counter() - start) * 1000)
        ranked = doc_ranking(results)[:max_k]
        for k in ks:
            for metric, fn in (("hit", hit_at_k), ("recall", recall_at_k), ("ndcg", ndcg_at_k)):
                key = f"{metric}@{k}"
                sums[key] = sums.get(key, 0.0) + fn(ranked, q.relevant_doc_ids, k)
        sums["mrr"] = sums.get("mrr", 0.0) + mrr_at_k(ranked, q.relevant_doc_ids, max_k)
        if not hit_at_k(ranked, q.relevant_doc_ids, 1):
            failures.append({"id": q.id, "question": q.question, "expected": sorted(q.relevant_doc_ids), "got": ranked[:3]})
    n = len(queries) or 1
    return RetrievalReport(
        name=retriever.name,
        metrics={key: value / n for key, value in sums.items()},
        latency_ms_p50=statistics.median(latencies) if latencies else 0.0,
        failures=failures,
    )


def format_table(reports: list[RetrievalReport], ks: tuple[int, ...] = (1, 3, 5)) -> str:
    columns = [f"hit@{k}" for k in ks] + [f"recall@{ks[-1]}", "mrr", f"ndcg@{ks[-1]}"]
    lines = [
        "| retriever | " + " | ".join(columns) + " | p50 latency |",
        "|---|" + "---:|" * len(columns) + "---:|",
    ]
    for r in reports:
        cells = " | ".join(f"{r.metrics.get(c, 0.0):.3f}" for c in columns)
        lines.append(f"| {r.name} | {cells} | {r.latency_ms_p50:.1f} ms |")
    return "\n".join(lines)


# --- generation eval (LLM-as-judge) ------------------------------------------------------


class JudgeVerdict(BaseModel):
    correct: bool
    faithful: bool
    explanation: str


JUDGE_SYSTEM = """You grade answers produced by a retrieval-augmented QA system.

- "correct": the answer agrees with the reference answer on every fact the reference states. Extra detail is fine if it is true.
- "faithful": every claim in the answer is supported by the retrieved passages. An answer can be correct but unfaithful if it relied on outside knowledge.
Give a one-sentence explanation."""


def evaluate_generation(
    pipeline: RAGPipeline,
    queries: list[EvalQuery],
    judge_client: Any,
    judge_model: str = DEFAULT_MODEL,
) -> dict[str, float]:
    totals = {"correct": 0, "faithful": 0, "cited_relevant_doc": 0}
    scored = [q for q in queries if q.reference_answer]
    for q in scored:
        result = pipeline.ask(q.question)
        cited_docs = {s.chunk.doc_id for s in result.sources if s.chunk.id in result.citations}
        totals["cited_relevant_doc"] += bool(cited_docs & q.relevant_doc_ids)
        passages = "\n\n".join(s.chunk.render() for s in result.sources)
        verdict = structured_call(
            judge_client,
            system=JUDGE_SYSTEM,
            prompt=(
                f"<question>{q.question}</question>\n<reference>{q.reference_answer}</reference>\n"
                f"<answer>{result.answer}</answer>\n<passages>\n{passages}\n</passages>"
            ),
            schema=JudgeVerdict,
            model=judge_model,
            effort="low",
        )
        totals["correct"] += verdict.correct
        totals["faithful"] += verdict.faithful
    n = len(scored) or 1
    return {f"{key}_rate": value / n for key, value in totals.items()} | {"n": float(len(scored))}
