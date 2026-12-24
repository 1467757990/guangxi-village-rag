import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


class Settings(BaseModel):
    app_name: str = "桂村智库 · 广西传统村落研学助手"
    app_version: str = "2.0.0"

    # LLM settings
    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama")  # ollama | deepseek | extractive
    deepseek_api_key: str = os.getenv("DEEPSEEK_API_KEY", "")
    deepseek_base_url: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    deepseek_model: str = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://100.113.28.87:11434")
    ollama_llm_model: str = os.getenv("OLLAMA_LLM_MODEL", "qwen3.5:latest")
    ollama_embedding_model: str = os.getenv("OLLAMA_EMBEDDING_MODEL", "qwen3-embedding:8b")

    # Embedding & Vector Store
    embedding_backend: str = os.getenv("EMBEDDING_BACKEND", "ollama")  # ollama | local_svd
    milvus_uri: str = os.getenv("MILVUS_URI", "")  # e.g. http://milvus:19530 or ./data/index/milvus.db
    milvus_collection: str = os.getenv("MILVUS_COLLECTION", "guangxi_village_chunks")

    # Storage
    database_url: str = os.getenv(
        "DATABASE_URL",
        f"sqlite:///{(PROJECT_ROOT / 'data' / 'index' / 'guangxi_villages.db').as_posix()}",
    )
    index_dir: Path = Path(os.getenv("INDEX_DIR", str(PROJECT_ROOT / "data" / "index")))
    raw_books_dir: Path = Path(
        os.getenv("RAW_BOOKS_DIR", "/Users/lanjiawei/Code/building_QA_system_V1/assets")
    )

    # Cache (Exact + Semantic)
    redis_url: str = os.getenv("REDIS_URL", "redis://127.0.0.1:16379/0")
    cache_ttl_seconds: int = int(os.getenv("CACHE_TTL_SECONDS", "1800"))
    cache_enabled: bool = os.getenv("CACHE_ENABLED", "true").lower() != "false"
    semantic_cache_threshold: float = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.94"))

    # Retrieval & Pipeline tuning
    top_k_bm25: int = int(os.getenv("TOP_K_BM25", "15"))
    top_k_dense: int = int(os.getenv("TOP_K_DENSE", "15"))
    top_k_rerank: int = int(os.getenv("TOP_K_RERANK", "5"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))
    enable_query_rewrite: bool = os.getenv("ENABLE_QUERY_REWRITE", "true").lower() != "false"
    enable_llm_rerank: bool = os.getenv("ENABLE_LLM_RERANK", "false").lower() == "true"

    # Observability (OpenTelemetry + optional LangFuse)
    langfuse_host: str = os.getenv("LANGFUSE_HOST", "")
    langfuse_public_key: str = os.getenv("LANGFUSE_PUBLIC_KEY", "")
    langfuse_secret_key: str = os.getenv("LANGFUSE_SECRET_KEY", "")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    s.index_dir.mkdir(parents=True, exist_ok=True)
    return s
