"""Grounded answer generation with chunk-level citations."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from rag_system.llm import DEFAULT_MODEL, structured_call
from rag_system.retrievers import ScoredChunk

ANSWER_SYSTEM = """You answer questions using only the context passages you are given.

- Base every statement on the passages. Do not add facts from general knowledge.
- Cite the ids of the passages that support your answer.
- If the passages do not contain the answer, set "answerable" to false, say briefly what is missing, and cite nothing.
- Keep the answer short: one to three sentences."""


class CitedAnswer(BaseModel):
    answer: str
    citations: list[str] = Field(description="Ids of the passages that support the answer")
    answerable: bool = Field(description="False when the passages do not contain the answer")


def format_context(chunks: list[ScoredChunk]) -> str:
    return "\n\n".join(
        f'<passage id="{c.chunk.id}" title="{c.chunk.title}">\n{c.chunk.text}\n</passage>'
        for c in chunks
    )


def generate_answer(
    client: Any,
    question: str,
    chunks: list[ScoredChunk],
    model: str = DEFAULT_MODEL,
    effort: str = "medium",
) -> CitedAnswer:
    if not chunks:
        return CitedAnswer(answer="No relevant documents were found.", citations=[], answerable=False)
    result = structured_call(
        client,
        system=ANSWER_SYSTEM,
        prompt=f"<context>\n{format_context(chunks)}\n</context>\n\n<question>{question}</question>",
        schema=CitedAnswer,
        model=model,
        effort=effort,
    )
    # Drop citations to passages the model was never shown.
    allowed = {c.chunk.id for c in chunks}
    result.citations = [cid for cid in result.citations if cid in allowed]
    return result
