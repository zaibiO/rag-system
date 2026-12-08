"""Command line: `python -m rag_system {eval,ask,eval-generation}`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rag_system.chunking import chunk_documents
from rag_system.datasets import load_dataset
from rag_system.embeddings import make_embedder
from rag_system.evals import evaluate_generation, evaluate_retriever, format_table
from rag_system.pipeline import CONFIGS, RAGPipeline, RetrieverFactory


def _factory(args, needs_client: bool) -> tuple[RetrieverFactory, list]:
    docs, queries = load_dataset(args.data)
    chunks = chunk_documents(docs, args.chunk_size, args.chunk_overlap)
    print(f"Loaded {len(docs)} documents -> {len(chunks)} chunks, {len(queries)} queries", file=sys.stderr)
    client = None
    if needs_client:
        from rag_system.llm import make_client

        client = make_client()
    return RetrieverFactory(chunks, make_embedder(args.embedder), client), queries


def cmd_eval(args) -> None:
    configs = args.configs.split(",")
    factory, queries = _factory(args, needs_client="hybrid+claude-rerank" in configs)
    if args.limit:
        queries = queries[: args.limit]
    reports = []
    for config in configs:
        print(f"Evaluating {config} ...", file=sys.stderr)
        reports.append(evaluate_retriever(factory.build(config), queries))
    table = format_table(reports)
    print(table)
    if args.show_failures:
        for report in reports:
            print(f"\n{report.name}: {len(report.failures)} queries missed at rank 1")
            for failure in report.failures:
                print(f"  {failure['id']}: {failure['question']} expected={failure['expected']} got={failure['got']}")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(table + "\n", encoding="utf-8")


def cmd_ask(args) -> None:
    factory, _ = _factory(args, needs_client=True)
    pipeline = RAGPipeline(factory.build(args.config), factory.client, k=args.k)
    result = pipeline.ask(args.question)
    print(result.answer)
    print("\nSources:")
    for source in result.sources:
        mark = "*" if source.chunk.id in result.citations else " "
        print(f" {mark} {source.chunk.id:28s} {source.chunk.title}")


def cmd_eval_generation(args) -> None:
    factory, queries = _factory(args, needs_client=True)
    pipeline = RAGPipeline(factory.build(args.config), factory.client, k=args.k)
    if args.limit:
        queries = queries[: args.limit]
    scores = evaluate_generation(pipeline, queries, factory.client)
    for key, value in scores.items():
        print(f"{key:22s} {value:.3f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="rag_system")
    parser.add_argument("--data", default="data/handbook", help="dataset directory (JSONL or BEIR layout)")
    parser.add_argument("--embedder", default="st", help="'st' (BGE small), 'hashing', or any sentence-transformers model name")
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--chunk-overlap", type=int, default=100)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("eval", help="compare retrievers on labelled queries")
    p.add_argument("--configs", default="bm25,dense,hybrid,hybrid+rerank", help=f"comma-separated: {', '.join(CONFIGS)}")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", help="write the markdown table to this file")
    p.add_argument("--show-failures", action="store_true")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("ask", help="answer a question with citations")
    p.add_argument("question")
    p.add_argument("--config", default="hybrid+rerank", choices=CONFIGS)
    p.add_argument("-k", type=int, default=5)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("eval-generation", help="LLM-judged answer correctness and faithfulness")
    p.add_argument("--config", default="hybrid+rerank", choices=CONFIGS)
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=cmd_eval_generation)

    args = parser.parse_args(argv)
    args.func(args)
