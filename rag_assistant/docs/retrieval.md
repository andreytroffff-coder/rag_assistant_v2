# Retrieval modes

The retriever supports four modes:

- `dense` — the original Qdrant vector search baseline.
- `bm25` — lexical BM25 search over the text payloads loaded from Qdrant.
- `hybrid` — dense and BM25 candidates merged with weighted Reciprocal Rank Fusion.
- `hybrid_rerank` — hybrid candidates reranked by `BAAI/bge-reranker-v2-m3`.

The default is `hybrid`. Use `hybrid_rerank` when the additional CPU latency is
acceptable. To compare the baseline and enhanced modes from
the CLI:

```bash
python -m rag_assistant.main ask "что такое FastAPI?" --retrieval-mode dense
python -m rag_assistant.main ask "что такое FastAPI?" --retrieval-mode bm25
python -m rag_assistant.main ask "что такое FastAPI?" --retrieval-mode hybrid
python -m rag_assistant.main ask "что такое FastAPI?" --retrieval-mode hybrid_rerank
```

The API accepts the same value in the request body:

```json
{"query": "что такое FastAPI?", "retrieval_mode": "hybrid"}
```

`retrieval_top_k` controls the candidate pool and `final_top_k` controls the
number of chunks passed to the LLM. Dense and BM25 scores are kept separately;
the hybrid score is an RRF score and should not be compared with the original
dense similarity threshold.
