# RAG System: hybrid retrieval, reranking, and retrieval evals

A retrieval-augmented generation pipeline built to be **measured**, not just demoed. It compares BM25, dense embeddings, hybrid fusion and cross-encoder reranking on labelled queries, then answers questions with Claude using only the retrieved passages, with chunk-level citations.

```mermaid
flowchart LR
    D[Documents] --> C[Chunker<br/>boundary-aware, overlapping]
    C --> B[BM25 index]
    C --> E[Dense index<br/>BGE-small embeddings]
    Q[Question] --> B & E
    B --> F[Reciprocal rank fusion]
    E --> F
    F --> R[Cross-encoder reranker<br/>or Claude listwise reranker]
    R --> G[Claude: grounded answer<br/>+ citations, or 'not answerable']
    R -. labelled queries .-> M[Retrieval evals<br/>hit@k, recall@k, MRR, nDCG]
    G -. LLM judge .-> J[Generation evals<br/>correctness, faithfulness]
```

## Results

Retrieval on the bundled handbook dataset (18 documents, 26 hand-labelled queries, many deliberately paraphrased so keyword overlap is low, e.g. *"How much extra am I paid for carrying the pager?"* → the on-call policy):

| retriever | hit@1 | hit@3 | hit@5 | recall@5 | MRR | nDCG@5 | p50 latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.846 | 0.885 | 0.885 | 0.885 | 0.865 | 0.870 | 0.1 ms |
| Dense (BGE-small) | 0.808 | 1.000 | 1.000 | 1.000 | 0.885 | 0.914 | 12 ms |
| Hybrid (RRF) | 0.885 | 0.885 | 0.962 | 0.962 | 0.906 | 0.914 | 12 ms |
| **Hybrid → cross-encoder** | **0.962** | **1.000** | **1.000** | **1.000** | **0.981** | **0.983** | 121 ms |

Reranking lifts top-1 accuracy from 85% (BM25) to 96%, for about 110 ms of extra latency on CPU. Reproduce with `python -m rag_system eval`. The dataset is small, so treat these as a sanity check. For a standard benchmark, run the same command on BEIR SciFact (see below).

### What the evals showed

The evals caught two problems I would not have found by trying a few questions by hand:

1. **BM25 was leaking zero-score documents into fusion.** `rank_bm25` returns every document, including those that share no term with the query. In reciprocal rank fusion those arbitrary ranks count as votes, so hybrid scored *below* dense alone. The fix is to drop zero-score hits (`retrievers.py`).
2. **The fusion candidate pool must be small on small corpora.** With 40 candidates per retriever, the dense list covered the whole corpus. RRF then gave double credit to any document with even one shared keyword, which pushed out relevant documents that only dense retrieval found. Shrinking the pool to 10 raised hybrid hit@5 from 0.885 to 0.962:

| candidates per retriever | hit@1 | hit@5 | MRR |
|---:|---:|---:|---:|
| 40 | 0.885 | 0.885 | 0.903 |
| 10 | 0.885 | 0.962 | 0.906 |
| 5 | 0.885 | 0.962 | 0.913 |

## Features

- **Chunking**: recursive splitting on paragraph, line, sentence and word boundaries, with word-aligned overlap. Each chunk carries its document title for context.
- **Retrievers**: BM25 (`rank-bm25`), exact cosine dense search (`sentence-transformers`, BGE-small with its query instruction), and hybrid **reciprocal rank fusion**, which needs no score calibration between BM25 and cosine.
- **Reranking**: a local cross-encoder (`ms-marco-MiniLM-L-6-v2`), or **Claude as a listwise reranker** that grades every candidate 0–3 in one structured-output call.
- **Grounded generation**: Claude (`claude-opus-5-5`) answers from the passages only. It returns `{answer, citations, answerable}` as validated JSON, and citations to passages it was never shown are dropped.
- **Evals**: hit@k, recall@k, MRR and nDCG@k at document level, with p50 latency and a list of misses per retriever. An **LLM-as-judge** generation eval scores correctness against a reference answer and faithfulness to the retrieved passages.
- **Embedding cache**: passage embeddings are cached on disk by content hash, so re-running evals is fast.

## Quickstart

```bash
pip install -e ".[dev]"

# Retrieval evals (no API key needed)
python -m rag_system eval --show-failures

# Ask a question (needs ANTHROPIC_API_KEY)
python -m rag_system ask "What should I do if my work laptop is stolen?"

# LLM-judged answer quality
python -m rag_system eval-generation --limit 10

# Claude as the reranker
python -m rag_system eval --configs hybrid,hybrid+claude-rerank
```

Benchmark on BEIR SciFact (5k abstracts, 300 queries):

```bash
python scripts/download_beir.py scifact
python -m rag_system --data data/beir/scifact eval
```

Use your own documents by putting `corpus.jsonl` (`{id, title, text}`) and `queries.jsonl` (`{id, question, relevant_doc_ids, reference_answer}`) in a folder and passing `--data <folder>`.

## Design notes

- **Why RRF instead of a weighted score sum?** BM25 scores are unbounded and corpus-dependent, while cosine scores sit in [-1, 1]. Rank fusion sidesteps calibration entirely.
- **Why rerank only the top 20?** A cross-encoder reads the query and passage together, which makes it far more accurate than comparing two independent embeddings, but it costs one forward pass per pair. Cheap retrieval narrows the field and the expensive model orders it.
- **Why structured outputs for answers?** The answer, the citation ids and the "not answerable" flag come back as schema-validated JSON, so the pipeline can check citations against what was actually retrieved.
- **Refusal handling**: requests opt into server-side fallbacks, so a safety-classifier decline is retried on a fallback model inside the same call.

## Project layout

```
rag_system/
  chunking.py     boundary-aware chunker
  embeddings.py   BGE / hashing embedders, disk cache
  retrievers.py   BM25, dense, hybrid RRF
  rerank.py       cross-encoder and Claude rerankers
  generate.py     grounded answers with citations
  evals.py        retrieval metrics and LLM-judge generation eval
  pipeline.py     retriever configs and the RAG pipeline
  cli.py          eval / ask / eval-generation
data/handbook/    bundled corpus and labelled queries
results/          saved eval tables
tests/            offline tests (fake LLM client, hashing embedder)
```

## Tests

```bash
pytest
```

The tests run offline. They use a dependency-free hashing embedder and a fake Anthropic client, so they need no model downloads and no API key.
