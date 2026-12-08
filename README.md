# RAG System: hybrid retrieval, reranking, and retrieval evals

A retrieval-augmented generation pipeline built to be **measured**, not just demoed. It compares BM25, dense embeddings, hybrid fusion and cross-encoder reranking on labelled queries, then answers questions using only the retrieved passages, with chunk-level citations.

**It runs entirely for free.** Embeddings and reranking use local open-source models, and answers come from free LLMs on [OpenRouter](https://openrouter.ai).

```mermaid
flowchart LR
    D[Documents] --> C[Chunker<br/>boundary-aware, overlapping]
    C --> B[BM25 index]
    C --> E[Dense index<br/>BGE-small, local]
    Q[Question] --> B & E
    B --> F[Reciprocal rank fusion]
    E --> F
    F --> R[Cross-encoder reranker, local<br/>or LLM listwise reranker]
    R --> G[Free LLM via OpenRouter:<br/>grounded answer + citations<br/>or 'not answerable']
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

Reranking lifts top-1 accuracy from 85% (BM25) to 96%, for about 110 ms of extra latency on CPU. Reproduce with `python -m rag_system eval`. No API key is needed, because retrieval runs fully locally. The dataset is small, so treat these as a sanity check; for a standard benchmark, run the same command on BEIR SciFact (see below).

With the free LLM (`nvidia/nemotron-3.5-super-vl:free`):

| eval | result |
|---|---|
| Generation, LLM-judged (8 questions) | 100% correct, 100% faithful to the passages, 100% cite the right document |
| Unanswerable question (*"What is the CEO's favourite colour?"*) | Says the passages don't contain it, and cites nothing |
| Hybrid → **LLM reranker** (10 questions) | hit@1 **1.000** vs 0.900 for hybrid alone, but ~9.7 s per query vs 12 ms |

The LLM reranker matches the cross-encoder's quality on this set but is roughly 80× slower than it, which is why the local cross-encoder is the default.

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
- **Reranking**: a local cross-encoder (`ms-marco-MiniLM-L-6-v2`), or an **LLM as a listwise reranker** that grades every candidate 0–3 in one call.
- **Grounded generation**: the LLM answers from the passages only. It returns `{answer, citations, answerable}` as JSON validated with Pydantic, and citations to passages it was never shown are dropped.
- **Works with any free model**: the JSON schema goes in the prompt, replies are validated locally, and invalid JSON gets one automatic repair attempt, so it doesn't depend on a model's native structured-output support. OpenRouter falls back to other free models when the main one is rate-limited.
- **Evals**: hit@k, recall@k, MRR and nDCG@k at document level, with p50 latency and a list of misses per retriever. An **LLM-as-judge** generation eval scores correctness against a reference answer and faithfulness to the retrieved passages.
- **Embedding cache**: passage embeddings are cached on disk by content hash, so re-running evals is fast.

## Quickstart

```bash
pip install -e ".[dev]"

# Retrieval evals: fully local, no API key needed
python -m rag_system eval --show-failures
```

For answers and LLM-based evals, get a free key at [openrouter.ai/keys](https://openrouter.ai/keys), then:

```bash
cp .env.example .env          # Windows: copy .env.example .env
# put your key in .env:  OPENROUTER_API_KEY=sk-or-v1-...

python -m rag_system ask "What should I do if my work laptop is stolen?"
python -m rag_system eval-generation --limit 10
python -m rag_system eval --configs hybrid,hybrid+llm-rerank
```

Benchmark on BEIR SciFact (5k abstracts, 300 queries):

```bash
python scripts/download_beir.py scifact
python -m rag_system --data data/beir/scifact eval
```

Use your own documents by putting `corpus.jsonl` (`{id, title, text}`) and `queries.jsonl` (`{id, question, relevant_doc_ids, reference_answer}`) in a folder and passing `--data <folder>`.

## Models

| Setting (`.env`) | Default |
|---|---|
| `OPENROUTER_MODEL` | `nvidia/nemotron-3.5-super-vl:free` |
| `OPENROUTER_FALLBACK_MODELS` | `google/gemma-4-31b-it:free,nvidia/nemotron-3-ultra-550b-a55b:free` |

Any model on [openrouter.ai/models?q=free](https://openrouter.ai/models?q=free) works; the free list changes over time, so update these if a model disappears. Free models are rate-limited to roughly 20 requests a minute plus a small daily cap, which OpenRouter raises to 1,000 requests a day once you add $5 of credits. The client retries per-minute 429s with backoff. `eval-generation` makes two calls per question, so use `--limit` on the free tier. If OpenRouter replies *"No endpoints found matching your data policy"*, allow free-model endpoints in your [OpenRouter privacy settings](https://openrouter.ai/settings/privacy).

## Design notes

- **Why RRF instead of a weighted score sum?** BM25 scores are unbounded and corpus-dependent, while cosine scores sit in [-1, 1]. Rank fusion sidesteps calibration entirely.
- **Why rerank only the top 20?** A cross-encoder reads the query and passage together, which makes it far more accurate than comparing two independent embeddings, but it costs one forward pass per pair. Cheap retrieval narrows the field and the expensive model orders it.
- **Why validate JSON locally?** Free models vary in how well they follow output formats. A schema in the prompt plus local Pydantic validation, with one repair round, behaves the same on every model, and lets the pipeline check citations against what was actually retrieved.

## Project layout

```
rag_system/
  chunking.py     boundary-aware chunker
  embeddings.py   BGE / hashing embedders, disk cache
  retrievers.py   BM25, dense, hybrid RRF
  rerank.py       cross-encoder and LLM rerankers
  generate.py     grounded answers with citations
  llm.py          OpenRouter client, model fallbacks, JSON validation and repair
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

The tests run offline. They use a dependency-free hashing embedder and a fake OpenAI-compatible client, so they need no model downloads and no API key.
