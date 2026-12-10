"""Search documents with dense vectors, BM25 and an optional reranker."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Any, Literal


RetrievalMode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]


@dataclass
class SearchResult:
    """One search result independent of the database response format."""

    id: str
    text: str
    source: str
    chunk_id: int | str
    score: float
    dense_score: float | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None


def create_query_embedding(model: Any, query: str) -> list[float]:
    return model.encode(query).tolist()


def _tokens(text: str) -> list[str]:
    return re.findall(r"[\w]+", text.lower(), flags=re.UNICODE)


class QdrantRetriever:
    """Common retrieval pipeline used by the CLI and the API."""

    def __init__(self, client: Any, model: Any, settings: Any):
        self.client = client
        self.model = model
        self.settings = settings
        self.documents: list[SearchResult] = []
        self.bm25_documents: list[list[str]] = []
        self.bm25_idf: dict[str, float] = {}
        self.bm25_average_length = 0.0
        self.reranker = None

    def invalidate_indexes(self) -> None:
        """Clear the in-memory BM25 index after reindexing."""
        self.documents = []
        self.bm25_documents = []
        self.bm25_idf = {}
        self.bm25_average_length = 0.0

    def _load_bm25_index(self) -> None:
        if self.bm25_documents:
            return

        points = []
        offset = None
        while True:
            page, offset = self.client.scroll(
                collection_name=self.settings.collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            points.extend(page)
            if offset is None or not page:
                break

        self.documents = []
        for point in points:
            payload = point.payload or {}
            source = payload.get("source", "")
            chunk_id = payload.get("chunk_id", point.id)
            self.documents.append(
                SearchResult(
                    id=f"{source}:{chunk_id}",
                    text=payload.get("text", ""),
                    source=source,
                    chunk_id=chunk_id,
                    score=0.0,
                )
            )

        self.bm25_documents = [_tokens(document.text) for document in self.documents]
        document_frequency = Counter(
            token
            for document in self.bm25_documents
            for token in set(document)
        )
        document_count = len(self.bm25_documents)
        self.bm25_average_length = sum(
            len(document) for document in self.bm25_documents
        ) / max(document_count, 1)
        self.bm25_idf = {
            token: math.log(
                1 + (document_count - frequency + 0.5) / (frequency + 0.5)
            )
            for token, frequency in document_frequency.items()
        }

    def _dense_search(self, query: str, limit: int) -> list[SearchResult]:
        response = self.client.query_points(
            collection_name=self.settings.collection_name,
            query=create_query_embedding(self.model, query),
            limit=limit,
        )
        results = []
        for point in response.points:
            payload = point.payload or {}
            source = payload.get("source", "")
            chunk_id = payload.get("chunk_id", point.id)
            results.append(
                SearchResult(
                    id=f"{source}:{chunk_id}",
                    text=payload.get("text", ""),
                    source=source,
                    chunk_id=chunk_id,
                    score=float(point.score),
                    dense_score=float(point.score),
                )
            )
        return results

    def _bm25_search(self, query: str, limit: int) -> list[SearchResult]:
        self._load_bm25_index()
        query_tokens = _tokens(query)
        scores = []
        for document, frequencies in zip(
            self.bm25_documents,
            (Counter(document) for document in self.bm25_documents),
        ):
            score = 0.0
            for token in query_tokens:
                term_frequency = frequencies.get(token, 0)
                if not term_frequency:
                    continue
                denominator = term_frequency + 1.5 * (
                    1 - 0.75
                    + 0.75 * len(document) / max(self.bm25_average_length, 1)
                )
                score += self.bm25_idf.get(token, 0.0) * (
                    term_frequency * 2.5 / denominator
                )
            scores.append(score)

        indexes = sorted(
            range(len(scores)), key=lambda index: scores[index], reverse=True
        )[:limit]
        return [
            SearchResult(
                id=self.documents[index].id,
                text=self.documents[index].text,
                source=self.documents[index].source,
                chunk_id=self.documents[index].chunk_id,
                score=float(scores[index]),
                bm25_score=float(scores[index]),
            )
            for index in indexes
        ]

    def _hybrid_search(self, query: str, limit: int) -> list[SearchResult]:
        dense = self._dense_search(query, limit)
        bm25 = self._bm25_search(query, limit)
        dense_by_id = {result.id: result for result in dense}
        bm25_by_id = {result.id: result for result in bm25}
        dense_weight = self.settings.dense_weight
        bm25_weight = self.settings.bm25_weight
        rrf_k = self.settings.rrf_k

        results = []
        for result_id in set(dense_by_id) | set(bm25_by_id):
            result = dense_by_id.get(result_id) or bm25_by_id[result_id]
            dense_rank = next(
                (rank for rank, item in enumerate(dense, 1) if item.id == result_id),
                None,
            )
            bm25_rank = next(
                (rank for rank, item in enumerate(bm25, 1) if item.id == result_id),
                None,
            )
            result.dense_score = dense_by_id.get(result_id, result).dense_score
            result.bm25_score = bm25_by_id.get(result_id, result).bm25_score
            result.score = (
                (dense_weight / (rrf_k + dense_rank) if dense_rank else 0)
                + (bm25_weight / (rrf_k + bm25_rank) if bm25_rank else 0)
            )
            results.append(result)

        return sorted(results, key=lambda result: result.score, reverse=True)[:limit]

    def _rerank(self, query: str, results: list[SearchResult]) -> list[SearchResult]:
        if not results:
            return results
        if self.reranker is None:
            from sentence_transformers import CrossEncoder
            from transformers.utils.logging import disable_progress_bar

            disable_progress_bar()
            self.reranker = CrossEncoder(
                self.settings.reranker_model,
                cache_folder=self.settings.model_cache_dir,
                max_length=self.settings.reranker_max_length,
            )

        scores = self.reranker.predict(
            [(query, result.text) for result in results],
            show_progress_bar=False,
        )
        for result, score in zip(results, scores):
            result.rerank_score = float(score)
            result.score = result.rerank_score
        return sorted(results, key=lambda result: result.score, reverse=True)

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int | None = None,
    ) -> list[SearchResult]:
        if not query.strip():
            return []

        final_top_k = top_k or self.settings.final_top_k
        candidate_top_k = max(self.settings.retrieval_top_k, final_top_k)
        if mode == "dense":
            return self._dense_search(query, final_top_k)
        if mode == "bm25":
            return self._bm25_search(query, final_top_k)
        if mode not in ("hybrid", "hybrid_rerank"):
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        results = self._hybrid_search(query, candidate_top_k)
        if mode == "hybrid_rerank":
            results = self._rerank(query, results)
        return results[:final_top_k]


def search_qdrant(client, collection_name, query_embedding, top_k=5):
    """Backward-compatible dense-only search helper."""
    return client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        limit=top_k,
    )
