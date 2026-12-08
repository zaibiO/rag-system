"""Loaders for the bundled JSONL format and for BEIR benchmark datasets."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from rag_system.chunking import Document
from rag_system.evals import EvalQuery


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_jsonl_dataset(directory: Path) -> tuple[list[Document], list[EvalQuery]]:
    """corpus.jsonl: {id, title, text}; queries.jsonl: {id, question, relevant_doc_ids, reference_answer}."""
    docs = [Document(id=r["id"], title=r.get("title", ""), text=r["text"]) for r in _read_jsonl(directory / "corpus.jsonl")]
    queries = [
        EvalQuery(
            id=r["id"],
            question=r["question"],
            relevant_doc_ids=frozenset(r["relevant_doc_ids"]),
            reference_answer=r.get("reference_answer"),
        )
        for r in _read_jsonl(directory / "queries.jsonl")
    ]
    return docs, queries


def load_beir_dataset(directory: Path, split: str = "test") -> tuple[list[Document], list[EvalQuery]]:
    """BEIR layout: corpus.jsonl {_id, title, text}, queries.jsonl {_id, text}, qrels/<split>.tsv."""
    docs = [
        Document(id=str(r["_id"]), title=r.get("title", ""), text=r["text"])
        for r in _read_jsonl(directory / "corpus.jsonl")
    ]
    relevant: dict[str, set[str]] = {}
    with (directory / "qrels" / f"{split}.tsv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if int(row["score"]) > 0:
                relevant.setdefault(str(row["query-id"]), set()).add(str(row["corpus-id"]))
    queries = [
        EvalQuery(id=str(r["_id"]), question=r["text"], relevant_doc_ids=frozenset(relevant[str(r["_id"])]))
        for r in _read_jsonl(directory / "queries.jsonl")
        if str(r["_id"]) in relevant
    ]
    return docs, queries


def load_dataset(path: str | Path) -> tuple[list[Document], list[EvalQuery]]:
    directory = Path(path)
    if (directory / "qrels").is_dir():
        return load_beir_dataset(directory)
    return load_jsonl_dataset(directory)
