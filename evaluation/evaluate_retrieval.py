"""Evaluate retrieval modes and chunk sizes without changing the main collection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import uuid

import qdrant_client
from qdrant_client.models import Distance, VectorParams

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from rag_assistant.config import Settings
from rag_assistant.ingest import load_documents, split_documents, upload_to_qdrant
from rag_assistant.retriever import QdrantRetriever


DATASET_PATH = PROJECT_ROOT / "evaluation" / "questions.json"
DOCS_PATH = PROJECT_ROOT / "rag_assistant" / "docs"


def load_dataset() -> list[dict]:
    with DATASET_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def evaluate(
    retriever: QdrantRetriever,
    dataset: list[dict],
    mode: str,
    ks: list[int],
) -> dict:
    max_k = max(ks)
    recall_sums = {k: 0.0 for k in ks}
    reciprocal_rank_sum = 0.0

    for item in dataset:
        results = retriever.retrieve(item["question"], mode=mode, top_k=max_k)
        retrieved_sources = [result.source for result in results]
        relevant_sources = set(item["relevant_sources"])

        for k in ks:
            found_sources = set(retrieved_sources[:k]) & relevant_sources
            recall_sums[k] += len(found_sources) / len(relevant_sources)

        first_relevant_rank = next(
            (
                rank
                for rank, source in enumerate(retrieved_sources, start=1)
                if source in relevant_sources
            ),
            None,
        )
        if first_relevant_rank is not None:
            reciprocal_rank_sum += 1 / first_relevant_rank

    count = len(dataset)
    return {
        "mode": mode,
        "questions": count,
        "recall": {
            f"Recall@{k}": round(recall_sums[k] / count, 4)
            for k in ks
        },
        "MRR": round(reciprocal_rank_sum / count, 4),
    }


def create_eval_retriever(
    client,
    model,
    settings: Settings,
    chunks,
) -> tuple[QdrantRetriever, str]:
    collection_name = f"eval_{uuid.uuid4().hex[:12]}"
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=settings.vector_size,
            distance=Distance.COSINE,
        ),
    )
    upload_to_qdrant(chunks, model, client, collection_name)

    eval_settings = settings.model_copy(
        update={
            "collection_name": collection_name,
            "model_cache_dir": str(PROJECT_ROOT / "model_cache"),
        }
    )
    return QdrantRetriever(client, model, eval_settings), collection_name


def print_results(results: list[dict], ks: list[int]) -> None:
    headers = ["chunk_size", "mode", *[f"Recall@{k}" for k in ks], "MRR"]
    print("\t".join(headers))
    for result in results:
        row = [
            str(result["chunk_size"]),
            result["mode"],
            *[str(result["recall"][f"Recall@{k}"]) for k in ks],
            str(result["MRR"]),
        ]
        print("\t".join(row))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare retrieval modes and chunk sizes on 30 questions."
    )
    parser.add_argument(
        "--modes",
        default="hybrid,hybrid_rerank",
        help="Comma-separated modes: dense,bm25,hybrid,hybrid_rerank",
    )
    parser.add_argument(
        "--chunk-sizes",
        default="100,200",
        help="Comma-separated character chunk sizes",
    )
    parser.add_argument(
        "--ks",
        default="1,3,5,10",
        help="Comma-separated k values for Recall@k",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "evaluation" / "results.json"),
    )
    args = parser.parse_args()

    dataset = load_dataset()
    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    chunk_sizes = [int(size.strip()) for size in args.chunk_sizes.split(",")]
    ks = [int(k.strip()) for k in args.ks.split(",")]

    print(f"Загружено вопросов: {len(dataset)}", flush=True)
    print(f"Режимы: {', '.join(modes)}", flush=True)
    print(f"Размеры чанков: {', '.join(map(str, chunk_sizes))}", flush=True)

    settings = Settings()
    from sentence_transformers import SentenceTransformer

    print("Подключение к Qdrant...", flush=True)
    client = qdrant_client.QdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
    )
    print("Загрузка embedding-модели...", flush=True)
    model = SentenceTransformer(
        settings.embedding_model,
        cache_folder=str(PROJECT_ROOT / "model_cache"),
    )
    documents = load_documents(str(DOCS_PATH))
    print(f"Загружено документов: {len(documents)}", flush=True)
    all_results = []

    for chunk_size in chunk_sizes:
        print(f"\nИндексация: chunk_size={chunk_size}...", flush=True)
        chunks = split_documents(
            documents,
            chunk_size=chunk_size,
            overlap=min(settings.chunk_overlap, chunk_size - 1),
        )
        retriever, collection_name = create_eval_retriever(
            client, model, settings, chunks
        )
        try:
            for mode in modes:
                print(f"Оценка режима: {mode}...", flush=True)
                metrics = evaluate(retriever, dataset, mode, ks)
                metrics["chunk_size"] = chunk_size
                all_results.append(metrics)
        finally:
            client.delete_collection(collection_name)

    print_results(all_results, ks)
    with Path(args.output).open("w", encoding="utf-8") as file:
        json.dump(all_results, file, ensure_ascii=False, indent=2)
    print(f"\nРезультаты сохранены в {args.output}")


if __name__ == "__main__":
    main()
