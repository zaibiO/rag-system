| retriever | hit@1 | hit@3 | hit@5 | recall@5 | mrr | ndcg@5 | p50 latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 0.846 | 0.885 | 0.885 | 0.885 | 0.865 | 0.870 | 0.1 ms |
| dense[BAAI/bge-small-en-v1.5] | 0.808 | 1.000 | 1.000 | 1.000 | 0.885 | 0.914 | 12.5 ms |
| hybrid(bm25+dense[BAAI/bge-small-en-v1.5]) | 0.885 | 0.885 | 0.962 | 0.962 | 0.906 | 0.914 | 11.8 ms |
| hybrid(bm25+dense[BAAI/bge-small-en-v1.5]) -> cross-encoder[ms-marco-MiniLM-L-6-v2] | 0.962 | 1.000 | 1.000 | 1.000 | 0.981 | 0.983 | 121.3 ms |
