from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import logging
from pathlib import Path
from typing import Literal

from rag_assistant.runtime import configure_runtime_logging

configure_runtime_logging()

from rag_assistant.config import Settings
from rag_assistant.ingest import (
    load_documents,
    split_documents,
    upload_to_qdrant,
)
from rag_assistant.retriever import QdrantRetriever
from rag_assistant.llm import extract_context, generate_answer, extract_sources


import qdrant_client
from qdrant_client.models import Distance, VectorParams
from sentence_transformers import SentenceTransformer


logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG Assistant API",
    description="Simple RAG service with Qdrant and LLM",
    version="1.0.0",
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static",
)

settings = Settings()

client = qdrant_client.QdrantClient(
    host=settings.qdrant_host,
    port=settings.qdrant_port,
)

embedding_model = SentenceTransformer(
    settings.embedding_model,
    cache_folder=settings.model_cache_dir
)
retriever = QdrantRetriever(client, embedding_model, settings)

class QuestionRequest(BaseModel):
    query: str
    retrieval_mode: Literal["dense", "bm25", "hybrid", "hybrid_rerank"] | None = None


class QuestionResponse(BaseModel):
    answer: str
    sources: list[dict] = Field(default_factory=list)


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "collection": settings.collection_name,
    }

@app.post(
    "/ask",
    response_model=QuestionResponse
)
async def ask(request: QuestionRequest):

    try:
        mode = request.retrieval_mode or settings.retrieval_mode
        results = retriever.retrieve(request.query, mode=mode, top_k=settings.top_k)

        context = extract_context(results)

        answer = generate_answer(
            query=request.query,
            context=context,
            api_key=settings.llm_api_key,
        )

        sources = extract_sources(results)

        return QuestionResponse(
            answer=answer,
            sources=sources,
        )

    except Exception as e:
        logger.exception("Error while processing request")
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )

@app.post("/reindex")
async def reindex():

    try:
        if client.collection_exists(settings.collection_name):
            client.delete_collection(settings.collection_name)
        client.create_collection(
            collection_name=settings.collection_name,
            vectors_config=VectorParams(
                size=settings.vector_size,
                distance=Distance.COSINE,
            ),
        )

        documents = load_documents("./rag_assistant/docs")

        chunks = split_documents(
            documents,
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
        )

        upload_to_qdrant(
            chunks,
            embedding_model,
            client,
            settings.collection_name,
        )
        retriever.invalidate_indexes()

        return {
            "status": "success",
            "chunks_uploaded": len(chunks),
        }

    except Exception as e:
        logger.exception("Reindex failed")

        raise HTTPException(
            status_code=500,
            detail=str(e),
        )
