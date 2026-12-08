from pathlib import Path
from types import SimpleNamespace

import pytest

from rag_system.chunking import Document, chunk_documents, chunk_text
from rag_system.datasets import load_dataset
from rag_system.embeddings import HashingEmbedder
from rag_system.evals import evaluate_retriever, mrr_at_k, ndcg_at_k, recall_at_k
from rag_system.generate import CitedAnswer
from rag_system.llm import LLMError, structured_call
from rag_system.pipeline import RAGPipeline, RetrieverFactory
from rag_system.rerank import LLMReranker, PassageGrade, PassageGrades, RerankingRetriever
from rag_system.retrievers import reciprocal_rank_fusion

DATA = Path(__file__).resolve().parents[1] / "data" / "handbook"


class FakeClient:
    """Stands in for openai.OpenAI pointed at OpenRouter: returns queued replies.

    A reply can be a Pydantic object (sent as JSON) or a raw string (sent as-is).
    """

    def __init__(self, replies):
        self.calls = []
        replies = list(replies)

        def create(**kwargs):
            self.calls.append(kwargs | {"messages": list(kwargs["messages"])})
            reply = replies.pop(0)
            text = reply if isinstance(reply, str) else reply.model_dump_json()
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")])

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))


@pytest.fixture(scope="module")
def handbook():
    docs, queries = load_dataset(DATA)
    return chunk_documents(docs, 400, 60), queries


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} talks about topic {i % 7}." for i in range(200))
    chunks = chunk_text(text, max_chars=300, overlap=50)
    assert len(chunks) > 5
    assert all(len(c) <= 300 for c in chunks)
    # Overlap: each chunk begins with words from the end of the previous one.
    assert chunks[1].split()[0] in chunks[0]


def test_short_document_is_one_chunk():
    chunks = chunk_documents([Document(id="d", text="Short text.", title="T")])
    assert [c.id for c in chunks] == ["d#0"]
    assert chunks[0].render() == "T\nShort text."


def test_rrf_rewards_agreement():
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]]))
    assert fused["a"] == fused["b"] > fused["c"] == fused["d"]


def test_metrics():
    ranked, relevant = ["x", "a", "y", "b"], frozenset({"a", "b"})
    assert recall_at_k(ranked, relevant, 2) == 0.5
    assert mrr_at_k(ranked, relevant, 10) == 0.5
    assert 0 < ndcg_at_k(ranked, relevant, 4) < 1
    assert ndcg_at_k(["a", "b"], relevant, 2) == pytest.approx(1.0)


def test_bm25_and_hybrid_find_the_right_documents(handbook):
    chunks, queries = handbook
    factory = RetrieverFactory(chunks, HashingEmbedder())
    for config in ("bm25", "dense", "hybrid"):
        report = evaluate_retriever(factory.build(config), queries)
        assert report.metrics["hit@5"] >= 0.6, (config, report.metrics)


def test_llm_reranker_orders_by_grade(handbook):
    chunks, _ = handbook
    base = RetrieverFactory(chunks, HashingEmbedder()).build("bm25")
    candidates = base.retrieve("robot error E57", 3)
    ids = [c.chunk.id for c in candidates]
    grades = PassageGrades(grades=[PassageGrade(passage_id=ids[0], relevance=0), PassageGrade(passage_id=ids[2], relevance=3)])
    client = FakeClient([grades])
    reranked = RerankingRetriever(base, LLMReranker(client), candidate_k=3).retrieve("robot error E57", 2)
    assert reranked[0].chunk.id == ids[2]


def test_structured_call_repairs_invalid_json(monkeypatch):
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    monkeypatch.delenv("OPENROUTER_FALLBACK_MODELS", raising=False)
    good = CitedAnswer(answer="ok", citations=[], answerable=True)
    client = FakeClient(["Sure! Here you go: {not json", "```json\n" + good.model_dump_json() + "\n```"])
    result = structured_call(client, system="s", prompt="p", schema=CitedAnswer)
    assert result == good
    first, second = client.calls
    assert first["model"] == "nvidia/nemotron-3.5-super-vl:free"
    assert first["extra_body"]["models"][0] == first["model"] and len(first["extra_body"]["models"]) == 3
    assert "JSON Schema" in first["messages"][0]["content"]
    assert second["messages"][-1]["content"].startswith("That reply was not valid")


def test_structured_call_gives_up_after_one_repair():
    client = FakeClient(["nope", "still nope"])
    with pytest.raises(LLMError):
        structured_call(client, system="s", prompt="p", schema=CitedAnswer)


def test_pipeline_drops_citations_it_never_showed(handbook):
    chunks, _ = handbook
    retriever = RetrieverFactory(chunks, HashingEmbedder()).build("bm25")
    shown = retriever.retrieve("What does error code E57 mean?", 3)
    fake = CitedAnswer(answer="Battery temperature is out of range.", citations=[shown[0].chunk.id, "made-up#9"], answerable=True)
    client = FakeClient([fake])
    result = RAGPipeline(retriever, client, k=3).ask("What does error code E57 mean?")
    assert result.citations == [shown[0].chunk.id]
    request = client.calls[0]
    assert "E57" in request["messages"][-1]["content"]
