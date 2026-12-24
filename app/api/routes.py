from __future__ import annotations

import json

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import Response, StreamingResponse
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    StatsResponse,
    VillageItem,
    VillagesResponse,
)
from app.db.models import PassageChunk, QueryLog, Village
from app.db.session import db_dependency
from app.observability.metrics import render_prometheus_metrics
from app.observability.tracing import OTEL_AVAILABLE
from app.rag.pipeline import RagPipeline
from app.rag.sql_engine import get_corridor_summary_sql

router = APIRouter()


def _get_pipeline(request: Request) -> RagPipeline:
    return request.app.state.pipeline


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health(request: Request, db: Session = Depends(db_dependency)) -> HealthResponse:
    pipeline = _get_pipeline(request)
    v_cnt = db.query(func.count(Village.id)).scalar() or 0
    c_cnt = db.query(func.count(PassageChunk.id)).scalar() or 0
    return HealthResponse(
        status="ok",
        villages_count=int(v_cnt),
        chunks_count=int(c_cnt),
        index_loaded=pipeline.retriever.loaded,
        embedding_backend=pipeline.retriever.embedding_backend,
        embedding_model=pipeline.retriever.embedding_model,
        vector_store_backend=pipeline.retriever.vector_store_backend,
        cache_backend=pipeline.cache.backend_name,
        llm_provider=pipeline.settings.llm_provider,
        otel_enabled=OTEL_AVAILABLE,
    )


@router.get("/metrics", tags=["Observability"])
def metrics() -> Response:
    body, content_type = render_prometheus_metrics()
    return Response(content=body, media_type=content_type)


@router.post("/api/v1/chat", response_model=ChatResponse, tags=["RAG"])
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    pipeline = _get_pipeline(request)
    hist = [{"role": m.role, "content": m.content} for m in payload.history]
    result = await pipeline.answer(
        query=payload.query,
        history=hist,
        top_k=payload.top_k,
        use_cache=payload.use_cache,
        use_llm=payload.use_llm,
        use_llm_rerank=payload.use_llm_rerank,
        provider_override=payload.provider,
    )
    return ChatResponse(**result)


@router.post("/api/v1/chat/stream", tags=["RAG"])
async def chat_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
    pipeline = _get_pipeline(request)
    hist = [{"role": m.role, "content": m.content} for m in payload.history]

    async def event_generator():
        async for evt in pipeline.stream_answer(
            query=payload.query,
            history=hist,
            top_k=payload.top_k,
            use_cache=payload.use_cache,
            use_llm=payload.use_llm,
            use_llm_rerank=payload.use_llm_rerank,
            provider_override=payload.provider,
        ):
            yield f"event: {evt['event']}\ndata: {json.dumps(evt['data'], ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/api/v1/villages", response_model=VillagesResponse, tags=["Structured SQL"])
def list_villages(
    corridor: str | None = Query(default=None),
    city: str | None = Query(default=None),
    ethnic: str | None = Query(default=None),
    q: str | None = Query(default=None),
    limit: int = Query(default=30, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(db_dependency),
) -> VillagesResponse:
    query = db.query(Village)
    if corridor:
        query = query.filter(Village.corridor == corridor)
    if city:
        query = query.filter(Village.city == city)
    if ethnic:
        query = query.filter(Village.ethnic_groups.contains(ethnic))
    if q:
        like_pat = f"%{q.strip()}%"
        query = query.filter(
            Village.full_label.like(like_pat)
            | Village.architecture_tags.like(like_pat)
            | Village.summary.like(like_pat)
        )

    total = query.count()
    rows = (
        query.order_by(Village.volume.asc(), Village.start_page.asc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return VillagesResponse(
        total=int(total),
        items=[
            VillageItem(
                id=v.id,
                name=v.name,
                full_label=v.full_label,
                corridor=v.corridor,
                volume=v.volume,
                city=v.city,
                county=v.county,
                town=v.town,
                ethnic_groups=v.ethnic_groups,
                dynasty=v.dynasty,
                architecture_tags=v.architecture_tags,
                start_page=v.start_page,
                end_page=v.end_page,
                summary=v.summary,
            )
            for v in rows
        ],
    )


@router.get("/api/v1/stats", response_model=StatsResponse, tags=["Observability"])
def get_stats(request: Request, db: Session = Depends(db_dependency)) -> StatsResponse:
    pipeline = _get_pipeline(request)
    v_total = int(db.query(func.count(Village.id)).scalar() or 0)
    c_total = int(db.query(func.count(PassageChunk.id)).scalar() or 0)
    corridors = get_corridor_summary_sql(db)
    recent_rows = db.query(QueryLog).order_by(QueryLog.id.desc()).limit(10).all()

    return StatsResponse(
        villages_total=v_total,
        chunks_total=c_total,
        corridors=corridors,
        embedding_backend=pipeline.retriever.embedding_backend,
        embedding_model=pipeline.retriever.embedding_model,
        embedding_dim=pipeline.retriever.embedding_dim,
        vector_store_backend=pipeline.retriever.vector_store_backend,
        cache_backend=pipeline.cache.backend_name,
        cache_hits=pipeline.cache.hits,
        exact_hits=pipeline.cache.exact_hits,
        semantic_hits=pipeline.cache.semantic_hits,
        cache_misses=pipeline.cache.misses,
        cache_hit_rate=pipeline.cache.hit_rate,
        otel_enabled=OTEL_AVAILABLE,
        recent_queries=[
            {
                "trace_id": r.trace_id,
                "query": r.query,
                "route": r.route,
                "cache_hit": bool(r.cache_hit),
                "latency_ms": r.latency_ms,
                "citation_count": r.citation_count,
            }
            for r in recent_rows
        ],
    )
