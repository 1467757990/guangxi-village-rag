from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import func

from app.api.routes import router
from app.cache.cache_manager import CacheManager
from app.config import Settings, get_settings
from app.db.models import PassageChunk
from app.db.session import get_session, init_db
from app.ingestion.indexer import build_hybrid_index
from app.ingestion.sample_seed import seed_sample_data
from app.observability.logging_config import configure_logging
from app.rag.llm_client import LLMClient
from app.rag.pipeline import RagPipeline
from app.rag.retriever import HybridRetriever

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(settings_override: Settings | None = None) -> FastAPI:
    settings = settings_override or get_settings()
    logger = configure_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        init_db()
        # Auto-seed public sample data when cloned on a fresh machine without raw PDFs
        with get_session() as db:
            chunk_cnt = int(db.query(func.count(PassageChunk.id)).scalar() or 0)
        if chunk_cnt == 0:
            seed_sample_data()

        retriever = HybridRetriever(index_dir=settings.index_dir)
        if not retriever.load():
            build_hybrid_index(prefer_ollama=False)
            retriever.load()

        cache = CacheManager(
            redis_url=settings.redis_url,
            ttl_seconds=settings.cache_ttl_seconds,
            enabled=settings.cache_enabled,
            semantic_threshold=settings.semantic_cache_threshold,
        )
        cache_backend = await cache.initialize()
        llm = LLMClient(settings=settings)
        pipeline = RagPipeline(retriever=retriever, cache=cache, llm=llm, settings=settings)
        pipeline.reload_entities()

        app.state.pipeline = pipeline
        logger.info(
            f"Service ready | docs={retriever.n_docs} | villages={len(pipeline.known_villages)} | "
            f"embedding={retriever.embedding_model} ({retriever.embedding_dim}d) | "
            f"vector_store={retriever.vector_store_backend} | cache={cache_backend}"
        )
        try:
            yield
        finally:
            await llm.aclose()
            await cache.close()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="面向《广西传统村落》（上/中/下册）的企业级高并发双引擎混合 RAG 系统 v2.0：多轮指代消解 + PostgreSQL 精确路由 + BM25/Milvus(qwen3-embedding:8b) RRF 混合检索 + 二阶段精排 + Redis 精确/语义双层缓存 + SSE 流式 + OpenTelemetry/Prometheus/Grafana 可观测性",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def telemetry_middleware(request: Request, call_next):
        trace_id = uuid4().hex[:12]
        t0 = perf_counter()
        response = await call_next(request)
        latency_ms = round((perf_counter() - t0) * 1000, 2)
        response.headers["X-Trace-Id"] = trace_id
        response.headers["X-Latency-Ms"] = str(latency_ms)
        if request.url.path.startswith("/api/"):
            logger.info(
                "http_request",
                extra={
                    "trace_id": trace_id,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "latency_ms": latency_ms,
                },
            )
        return response

    app.include_router(router)

    @app.get("/", include_in_schema=False)
    def serve_ui():
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
