from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    qdrant_host: str
    qdrant_port: int
    embedding_model: str
    collection_name: str
    llm_api_key: str
    model_name: str
    vector_size: int = 384
    chunk_size: int = 100
    chunk_overlap: int = 20
    top_k: int = 5
    min_score: float = 0.5
    model_cache_dir: str = "./model_cache"
    # Reranking is available explicitly, but should not make every request pay
    # for loading a 500M+ parameter model on a CPU-only machine.
    retrieval_mode: str = "hybrid"
    retrieval_top_k: int = 15
    final_top_k: int = 5
    dense_weight: float = 0.6
    bm25_weight: float = 0.4
    rrf_k: int = 60
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_max_length: int = 512

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


