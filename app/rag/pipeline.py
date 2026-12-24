"""
End-to-end Async Hybrid RAG Pipeline v2.0:
Multi-turn Query Rewriter -> Dual-Layer Cache (Exact + Vector Semantic Cache) ->
Dual-Engine Intent Router -> SQL Exact / Hybrid BM25+Dense(qwen3-embedding:8b/Milvus)+RRF ->
Two-Stage Reranker (Fast Structural + Optional Neural LLM Rerank) ->
Grounded Streaming Generation -> Smart Follow-Up Suggestions & OpenTelemetry Tracing
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from time import perf_counter
from typing import Any
from uuid import uuid4

from starlette.concurrency import run_in_threadpool

from app.cache.cache_manager import CacheManager
from app.config import Settings, get_settings
from app.db.models import QueryLog, Village
from app.db.session import get_session
from app.observability.metrics import ACTIVE_STREAMS, REQUEST_LATENCY, REQUESTS_TOTAL, RETRIEVAL_LATENCY
from app.observability.tracing import trace_span
from app.rag.llm_client import LLMClient
from app.rag.query_rewriter import rewrite_query_multiturn
from app.rag.reranker import rerank_candidates, rerank_with_neural_llm
from app.rag.retriever import HybridRetriever, RetrievedChunk
from app.rag.router import RouteDecision, route_query
from app.rag.sql_engine import get_corridor_summary_sql, query_villages_sql


def _format_sql_answer(query: str, total: int, rows: list[Village], is_count: bool, is_page: bool) -> str:
    if total == 0:
        return f"未在《广西传统村落》结构化书库中找到完全符合「{query}」的村落记录，您可以换个通道名称、民族或建筑特征再试试。"

    if is_page:
        lines = [f"已为您在三册书目中精确定位到 **{total}** 条村落出处："]
        for idx, v in enumerate(rows[:10], start=1):
            lines.append(
                f"{idx}. **{v.full_label}**（{v.corridor}）— 收录于 **《广西传统村落·{v.volume}》第 {v.start_page}–{v.end_page} 页**"
                + (f"｜代表建筑：{v.architecture_tags}" if v.architecture_tags else "")
            )
        return "\n".join(lines)

    header = f"根据《广西传统村落》（上/中/下三册）结构化书库统计，符合条件的传统村落共 **{total} 个**"
    if total > len(rows):
        header += f"（以下先展示前 {len(rows)} 个代表村落）："
    else:
        header += "："

    lines = [header]
    for idx, v in enumerate(rows[:20], start=1):
        meta_bits = [v.corridor, f"{v.volume} p.{v.start_page}"]
        if v.ethnic_groups:
            meta_bits.append(v.ethnic_groups)
        if v.dynasty:
            meta_bits.append(f"{v.dynasty}代")
        lines.append(f"{idx}. **{v.full_label}**（{' · '.join(meta_bits)}）")
    if is_count and total > 20:
        lines.append(f"\n> 想逐一查看其余 {total - 20} 个村落？点击顶部「探索村落图鉴」即可按通道、地市、民族自由筛选。")
    return "\n".join(lines)


def _build_semantic_bucket(
    decision: RouteDecision,
    k_final: int,
    use_llm: bool,
    use_llm_rerank: bool,
    provider_override: str | None,
) -> str:
    """Entity-isolated bucket key so semantic cache NEVER conflates two distinct villages or SQL filters."""
    f = decision.filters
    eth = ",".join(sorted(f.ethnic)) if isinstance(f.ethnic, list) else (f.ethnic or "")
    return "|".join(
        [
            decision.route,
            f"v={f.village_name or ''}",
            f"c={f.corridor or ''}",
            f"city={f.city or ''}",
            f"cnty={f.county or ''}",
            f"eth={eth}",
            f"vol={f.volume or ''}",
            f"tag={f.arch_tag or ''}",
            f"cnt={int(f.is_count_query)}",
            f"pg={int(f.is_page_lookup)}",
            f"k={k_final}",
            f"llm={int(use_llm)}",
            f"nr={int(use_llm_rerank)}",
            f"p={provider_override or ''}",
        ]
    )


def _generate_follow_up_questions(
    query: str,
    decision: RouteDecision,
    chunks: list[RetrievedChunk],
    sql_rows: list[Village],
) -> list[str]:
    suggestions: list[str] = []
    village = decision.filters.village_name or (chunks[0].village_name if chunks else (sql_rows[0].name if sql_rows else ""))
    corridor = decision.filters.corridor or (chunks[0].corridor if chunks else (sql_rows[0].corridor if sql_rows else ""))

    if village:
        if "页" not in query and "哪一册" not in query:
            suggestions.append(f"{village}收录在《广西传统村落》哪一册第几页？")
        if "宗祠" not in query and "建筑" not in query:
            suggestions.append(f"它的建筑布局、宗祠或民居形制有哪些特色？")
        else:
            suggestions.append(f"它的选址风水、水系格局或建村历史是怎样的？")
        if corridor:
            suggestions.append(f"{corridor}还有哪些与{village}风格相近的代表村落？")
    elif corridor:
        suggestions.append(f"{corridor}的传统民居在空间布局和营造材料上有哪些共同特点？")
        suggestions.append(f"{corridor}一共有多少个代表村落，分布在哪些地市？")
        suggestions.append(f"对比{corridor}与西江黄金水道的村落建筑风格差异")
    else:
        suggestions.extend(
            [
                "湘桂古道和黔桂古道的传统民居建筑形制有什么不同？",
                "广西侗族村落的鼓楼与风雨桥在空间选址上有哪些讲究？",
                "三册《广西传统村落》六大文化通道各收录了多少个村落？",
            ]
        )

    # Deduplicate and keep 3 concise prompts
    seen: set[str] = set()
    clean: list[str] = []
    for s in suggestions:
        if s not in seen and s != query:
            seen.add(s)
            clean.append(s)
        if len(clean) == 3:
            break
    return clean


class RagPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        cache: CacheManager,
        llm: LLMClient,
        settings: Settings | None = None,
    ):
        self.retriever = retriever
        self.cache = cache
        self.llm = llm
        self.settings = settings or get_settings()
        self.known_villages: set[str] = set()
        self.known_counties: set[str] = set()

    def reload_entities(self) -> None:
        with get_session() as db:
            rows = db.query(Village.name, Village.county).all()
        self.known_villages = {r[0] for r in rows if r[0]}
        self.known_counties = {r[1] for r in rows if r[1]}

    def _run_sql_step(self, decision: RouteDecision) -> tuple[int, list[Village], str]:
        t0 = perf_counter()
        with get_session() as db:
            f = decision.filters
            if f.is_count_query and not any(
                [f.corridor, f.city, f.county, f.ethnic, f.dynasty, f.arch_tag, f.village_name, f.volume]
            ):
                summary = get_corridor_summary_sql(db)
                total = sum(int(x["count"]) for x in summary)
                lines = [f"《广西传统村落》（上/中/下三册）共收录典型传统村落 **{total} 个**，按六大文化通道分布如下："]
                for item in summary:
                    lines.append(f"- **{item['corridor']}**（{item['volume']}）：**{item['count']} 个**")
                RETRIEVAL_LATENCY.labels(stage="sql").observe(perf_counter() - t0)
                return total, [], "\n".join(lines)

            total, rows = query_villages_sql(db, f, limit=25)
            sql_text = _format_sql_answer("", total, rows, f.is_count_query, f.is_page_lookup)
        RETRIEVAL_LATENCY.labels(stage="sql").observe(perf_counter() - t0)
        return total, rows, sql_text

    def _serialize_citations(self, chunks: list[RetrievedChunk], villages: list[Village]) -> list[dict[str, Any]]:
        citations: list[dict[str, Any]] = []
        for idx, c in enumerate(chunks, start=1):
            citations.append(
                {
                    "index": idx,
                    "source_type": "passage",
                    "volume": c.volume,
                    "corridor": c.corridor,
                    "village_name": c.village_name,
                    "page": c.page,
                    "header": c.contextual_header,
                    "excerpt": c.content[:360],
                    "scores": {
                        "bm25": c.bm25_score,
                        "dense": c.dense_score,
                        "rrf": c.rrf_score,
                        "rerank": c.rerank_score,
                    },
                }
            )
        if not citations and villages:
            for idx, v in enumerate(villages[:8], start=1):
                citations.append(
                    {
                        "index": idx,
                        "source_type": "sql_village",
                        "volume": v.volume,
                        "corridor": v.corridor,
                        "village_name": v.name,
                        "page": v.start_page,
                        "header": f"《广西传统村落·{v.volume}》| {v.corridor} | {v.full_label} | p.{v.start_page}-{v.end_page}",
                        "excerpt": v.summary[:360] or v.full_label,
                        "scores": {"sql_exact": 1.0},
                    }
                )
        return citations

    def _log_query(self, trace_id: str, query: str, route: str, cache_hit: bool, latency_ms: int, citations: int) -> None:
        try:
            with get_session() as db:
                db.add(
                    QueryLog(
                        trace_id=trace_id,
                        query=query[:500],
                        route=route,
                        cache_hit=1 if cache_hit else 0,
                        latency_ms=latency_ms,
                        citation_count=citations,
                    )
                )
                db.commit()
        except Exception:
            pass

    async def answer(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
        top_k: int | None = None,
        use_cache: bool = True,
        use_llm: bool = True,
        use_llm_rerank: bool = False,
        provider_override: str | None = None,
    ) -> dict[str, Any]:
        trace_id = uuid4().hex[:12]
        t0 = perf_counter()
        timings: dict[str, float] = {}
        k_final = top_k or self.settings.top_k_rerank
        hist = history or []

        with trace_span("rag.pipeline", {"trace_id": trace_id, "use_cache": use_cache, "use_llm": use_llm}):
            # 1. Multi-turn Query Rewrite (coreference resolution)
            t_rw = perf_counter()
            rw = await rewrite_query_multiturn(
                query=query,
                history=hist,
                known_villages=self.known_villages,
                settings=self.settings,
                use_llm=use_llm,
            )
            effective_query = rw.rewritten_query
            timings["rewrite"] = round((perf_counter() - t_rw) * 1000, 2)

            extra_key = f"k={k_final}|llm={int(use_llm)}|nr={int(use_llm_rerank)}|p={provider_override or ''}"
            cache_key = self.cache.make_key("chat", effective_query, extra_key)

            # 2. Fast Exact Cache Lookup (sub-5ms, zero embedding cost!)
            if use_cache:
                t_c1 = perf_counter()
                exact_hit = await self.cache.get_exact(cache_key)
                if exact_hit is not None:
                    timings["cache"] = round((perf_counter() - t_c1) * 1000, 2)
                    latency_ms = round((perf_counter() - t0) * 1000, 2)
                    timings["total"] = latency_ms
                    resp = {
                        **exact_hit,
                        "trace_id": trace_id,
                        "query": query,
                        "rewritten_query": effective_query,
                        "did_rewrite": rw.did_rewrite,
                        "cache_hit": True,
                        "cache_match_type": "exact",
                        "semantic_similarity": 1.0,
                        "stage_timings_ms": timings,
                        "latency_ms": latency_ms,
                    }
                    REQUESTS_TOTAL.labels(endpoint="/api/v1/chat", route=exact_hit["route"], status="200").inc()
                    REQUEST_LATENCY.labels(endpoint="/api/v1/chat", route=exact_hit["route"]).observe(latency_ms / 1000)
                    return resp

            # 3. Dual-Engine Intent Routing
            decision = route_query(effective_query, self.known_villages, self.known_counties)
            semantic_bucket = _build_semantic_bucket(
                decision, k_final, use_llm, use_llm_rerank, provider_override
            )

            # 4. Compute Query Vector ONCE (shared by Semantic Cache + Dense Retrieval!)
            query_vec = None
            if use_cache or decision.route != "sql_exact":
                t_emb = perf_counter()
                query_vec = await run_in_threadpool(self.retriever.encode_query, effective_query)
                timings["embed"] = round((perf_counter() - t_emb) * 1000, 2)

            # 5. Vector Semantic Cache Lookup (entity-isolated)
            if use_cache:
                t_c2 = perf_counter()
                sem_hit, sim = await self.cache.get_semantic(query_vec, semantic_bucket)
                timings["cache"] = round((perf_counter() - t_c2) * 1000, 2)
                if sem_hit is not None:
                    latency_ms = round((perf_counter() - t0) * 1000, 2)
                    timings["total"] = latency_ms
                    resp = {
                        **sem_hit,
                        "trace_id": trace_id,
                        "query": query,
                        "rewritten_query": effective_query,
                        "did_rewrite": rw.did_rewrite,
                        "cache_hit": True,
                        "cache_match_type": "semantic",
                        "semantic_similarity": sim,
                        "stage_timings_ms": timings,
                        "latency_ms": latency_ms,
                    }
                    REQUESTS_TOTAL.labels(endpoint="/api/v1/chat", route=sem_hit["route"], status="200").inc()
                    REQUEST_LATENCY.labels(endpoint="/api/v1/chat", route=sem_hit["route"]).observe(latency_ms / 1000)
                    return resp

            # 6. Execute Chosen Engine
            sql_rows: list[Village] = []
            sql_context = ""
            reranked_chunks: list[RetrievedChunk] = []

            if decision.route == "sql_exact":
                t_sql = perf_counter()
                with trace_span("rag.sql"):
                    _, sql_rows, sql_context = await run_in_threadpool(self._run_sql_step, decision)
                timings["sql"] = round((perf_counter() - t_sql) * 1000, 2)
                answer_text = sql_context
                provider_used = "sql_exact"
                model_used = "sqlalchemy-parameterized"
                prompt_tokens = 0
                completion_tokens = 0
            else:
                if decision.route == "hybrid_sql_rag":
                    t_sql = perf_counter()
                    with trace_span("rag.sql"):
                        total_v, sql_rows, sql_summary = await run_in_threadpool(self._run_sql_step, decision)
                    timings["sql"] = round((perf_counter() - t_sql) * 1000, 2)
                    if total_v > 0:
                        sql_context = sql_summary

                t_ret = perf_counter()
                with trace_span("rag.hybrid_retrieve"):
                    candidates = await run_in_threadpool(
                        self.retriever.search_hybrid_rrf,
                        effective_query,
                        decision.filters if decision.route == "hybrid_sql_rag" else None,
                        None,
                        None,
                        None,
                        15,
                        query_vec,
                    )
                timings["retrieval"] = round((perf_counter() - t_ret) * 1000, 2)

                t_rr = perf_counter()
                with trace_span("rag.rerank", {"neural": use_llm_rerank}):
                    if use_llm_rerank and use_llm:
                        reranked_chunks = await rerank_with_neural_llm(
                            effective_query, candidates, decision.filters, k_final, self.settings
                        )
                    else:
                        reranked_chunks = await run_in_threadpool(
                            rerank_candidates, effective_query, candidates, decision.filters, k_final
                        )
                timings["rerank"] = round((perf_counter() - t_rr) * 1000, 2)

                t_llm = perf_counter()
                with trace_span("rag.generate"):
                    gen = await self.llm.generate(
                        query=effective_query,
                        chunks=reranked_chunks,
                        sql_context=sql_context,
                        history=hist,
                        use_llm=use_llm,
                        provider_override=provider_override,
                    )
                timings["llm"] = round((perf_counter() - t_llm) * 1000, 2)
                answer_text = gen.answer
                provider_used = gen.provider
                model_used = gen.model
                prompt_tokens = gen.prompt_tokens
                completion_tokens = gen.completion_tokens

            citations = self._serialize_citations(reranked_chunks, sql_rows)
            follow_ups = _generate_follow_up_questions(effective_query, decision, reranked_chunks, sql_rows)
            latency_ms = round((perf_counter() - t0) * 1000, 2)
            timings["total"] = latency_ms

            payload = {
                "trace_id": trace_id,
                "query": query,
                "rewritten_query": effective_query,
                "did_rewrite": rw.did_rewrite,
                "route": decision.route,
                "route_reason": decision.reason,
                "answer": answer_text,
                "citations": citations,
                "follow_up_questions": follow_ups,
                "cache_hit": False,
                "cache_match_type": "miss",
                "semantic_similarity": 0.0,
                "cache_backend": self.cache.backend_name,
                "provider": provider_used,
                "model": model_used,
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
                "stage_timings_ms": timings,
                "latency_ms": latency_ms,
            }

            if use_cache:
                await self.cache.set_json(
                    cache_key,
                    payload,
                    query_vec=query_vec,
                    semantic_bucket=semantic_bucket,
                )

            REQUESTS_TOTAL.labels(endpoint="/api/v1/chat", route=decision.route, status="200").inc()
            REQUEST_LATENCY.labels(endpoint="/api/v1/chat", route=decision.route).observe(latency_ms / 1000)
            await run_in_threadpool(
                self._log_query, trace_id, effective_query, decision.route, False, int(latency_ms), len(citations)
            )
            return payload

    async def stream_answer(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
        top_k: int | None = None,
        use_cache: bool = True,
        use_llm: bool = True,
        use_llm_rerank: bool = False,
        provider_override: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yields structured SSE events: `meta` -> `delta`* -> `done`."""
        ACTIVE_STREAMS.inc()
        trace_id = uuid4().hex[:12]
        t0 = perf_counter()
        timings: dict[str, float] = {}
        k_final = top_k or self.settings.top_k_rerank
        hist = history or []

        try:
            yield {"event": "status", "data": {"message": "正在检索《广西传统村落》原文…"}}
            t_rw = perf_counter()
            rw = await rewrite_query_multiturn(
                query=query,
                history=hist,
                known_villages=self.known_villages,
                settings=self.settings,
                use_llm=use_llm,
            )
            effective_query = rw.rewritten_query
            timings["rewrite"] = round((perf_counter() - t_rw) * 1000, 2)

            extra_key = f"k={k_final}|llm={int(use_llm)}|nr={int(use_llm_rerank)}|p={provider_override or ''}"
            cache_key = self.cache.make_key("chat", effective_query, extra_key)

            # 1. Exact cache hit
            if use_cache:
                t_c1 = perf_counter()
                exact_hit = await self.cache.get_exact(cache_key)
                if exact_hit is not None:
                    timings["cache"] = round((perf_counter() - t_c1) * 1000, 2)
                    yield {
                        "event": "meta",
                        "data": {
                            "trace_id": trace_id,
                            "rewritten_query": effective_query,
                            "did_rewrite": rw.did_rewrite,
                            "route": exact_hit["route"],
                            "route_reason": exact_hit["route_reason"],
                            "cache_hit": True,
                            "cache_match_type": "exact",
                            "semantic_similarity": 1.0,
                            "citations": exact_hit["citations"],
                            "follow_up_questions": exact_hit.get("follow_up_questions", []),
                            "stage_timings_ms": timings,
                        },
                    }
                    text = exact_hit["answer"]
                    for i in range(0, len(text), 36):
                        yield {"event": "delta", "data": {"content": text[i : i + 36]}}
                    latency_ms = round((perf_counter() - t0) * 1000, 2)
                    timings["total"] = latency_ms
                    yield {
                        "event": "done",
                        "data": {
                            "latency_ms": latency_ms,
                            "cache_hit": True,
                            "cache_match_type": "exact",
                            "semantic_similarity": 1.0,
                            "stage_timings_ms": timings,
                            "follow_up_questions": exact_hit.get("follow_up_questions", []),
                        },
                    }
                    return

            decision = route_query(effective_query, self.known_villages, self.known_counties)
            semantic_bucket = _build_semantic_bucket(
                decision, k_final, use_llm, use_llm_rerank, provider_override
            )

            query_vec = None
            if use_cache or decision.route != "sql_exact":
                t_emb = perf_counter()
                query_vec = await run_in_threadpool(self.retriever.encode_query, effective_query)
                timings["embed"] = round((perf_counter() - t_emb) * 1000, 2)

            # 2. Semantic cache hit
            if use_cache:
                t_c2 = perf_counter()
                sem_hit, sim = await self.cache.get_semantic(query_vec, semantic_bucket)
                timings["cache"] = round((perf_counter() - t_c2) * 1000, 2)
                if sem_hit is not None:
                    yield {
                        "event": "meta",
                        "data": {
                            "trace_id": trace_id,
                            "rewritten_query": effective_query,
                            "did_rewrite": rw.did_rewrite,
                            "route": sem_hit["route"],
                            "route_reason": sem_hit["route_reason"],
                            "cache_hit": True,
                            "cache_match_type": "semantic",
                            "semantic_similarity": sim,
                            "citations": sem_hit["citations"],
                            "follow_up_questions": sem_hit.get("follow_up_questions", []),
                            "stage_timings_ms": timings,
                        },
                    }
                    text = sem_hit["answer"]
                    for i in range(0, len(text), 36):
                        yield {"event": "delta", "data": {"content": text[i : i + 36]}}
                    latency_ms = round((perf_counter() - t0) * 1000, 2)
                    timings["total"] = latency_ms
                    yield {
                        "event": "done",
                        "data": {
                            "latency_ms": latency_ms,
                            "cache_hit": True,
                            "cache_match_type": "semantic",
                            "semantic_similarity": sim,
                            "stage_timings_ms": timings,
                            "follow_up_questions": sem_hit.get("follow_up_questions", []),
                        },
                    }
                    return

            sql_rows: list[Village] = []
            sql_context = ""
            reranked_chunks: list[RetrievedChunk] = []

            if decision.route == "sql_exact":
                t_sql = perf_counter()
                _, sql_rows, sql_context = await run_in_threadpool(self._run_sql_step, decision)
                timings["sql"] = round((perf_counter() - t_sql) * 1000, 2)
                citations = self._serialize_citations([], sql_rows)
                follow_ups = _generate_follow_up_questions(effective_query, decision, [], sql_rows)
                yield {
                    "event": "meta",
                    "data": {
                        "trace_id": trace_id,
                        "rewritten_query": effective_query,
                        "did_rewrite": rw.did_rewrite,
                        "route": decision.route,
                        "route_reason": decision.reason,
                        "cache_hit": False,
                        "cache_match_type": "miss",
                        "semantic_similarity": 0.0,
                        "citations": citations,
                        "follow_up_questions": follow_ups,
                        "stage_timings_ms": timings,
                    },
                }
                for i in range(0, len(sql_context), 36):
                    yield {"event": "delta", "data": {"content": sql_context[i : i + 36]}}
                latency_ms = round((perf_counter() - t0) * 1000, 2)
                timings["total"] = latency_ms
                if use_cache:
                    await self.cache.set_json(
                        cache_key,
                        {
                            "trace_id": trace_id,
                            "query": query,
                            "rewritten_query": effective_query,
                            "did_rewrite": rw.did_rewrite,
                            "route": decision.route,
                            "route_reason": decision.reason,
                            "answer": sql_context,
                            "citations": citations,
                            "follow_up_questions": follow_ups,
                            "cache_hit": False,
                            "cache_match_type": "miss",
                            "semantic_similarity": 0.0,
                            "cache_backend": self.cache.backend_name,
                            "provider": "sql_exact",
                            "model": "sqlalchemy-parameterized",
                            "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                            "stage_timings_ms": timings,
                            "latency_ms": latency_ms,
                        },
                        query_vec=query_vec,
                        semantic_bucket=semantic_bucket,
                    )
                await run_in_threadpool(
                    self._log_query, trace_id, effective_query, decision.route, False, int(latency_ms), len(citations)
                )
                yield {
                    "event": "done",
                    "data": {
                        "latency_ms": latency_ms,
                        "cache_hit": False,
                        "cache_match_type": "miss",
                        "semantic_similarity": 0.0,
                        "stage_timings_ms": timings,
                        "follow_up_questions": follow_ups,
                    },
                }
                return

            if decision.route == "hybrid_sql_rag":
                t_sql = perf_counter()
                total_v, sql_rows, sql_summary = await run_in_threadpool(self._run_sql_step, decision)
                timings["sql"] = round((perf_counter() - t_sql) * 1000, 2)
                if total_v > 0:
                    sql_context = sql_summary

            t_ret = perf_counter()
            candidates = await run_in_threadpool(
                self.retriever.search_hybrid_rrf,
                effective_query,
                decision.filters if decision.route == "hybrid_sql_rag" else None,
                None,
                None,
                None,
                15,
                query_vec,
            )
            timings["retrieval"] = round((perf_counter() - t_ret) * 1000, 2)

            t_rr = perf_counter()
            if use_llm_rerank and use_llm:
                reranked_chunks = await rerank_with_neural_llm(
                    effective_query, candidates, decision.filters, k_final, self.settings
                )
            else:
                reranked_chunks = await run_in_threadpool(
                    rerank_candidates, effective_query, candidates, decision.filters, k_final
                )
            timings["rerank"] = round((perf_counter() - t_rr) * 1000, 2)

            citations = self._serialize_citations(reranked_chunks, sql_rows)
            follow_ups = _generate_follow_up_questions(effective_query, decision, reranked_chunks, sql_rows)

            yield {
                "event": "meta",
                "data": {
                    "trace_id": trace_id,
                    "rewritten_query": effective_query,
                    "did_rewrite": rw.did_rewrite,
                    "route": decision.route,
                    "route_reason": decision.reason,
                    "cache_hit": False,
                    "cache_match_type": "miss",
                    "semantic_similarity": 0.0,
                    "citations": citations,
                    "follow_up_questions": follow_ups,
                    "stage_timings_ms": timings,
                },
            }

            t_llm = perf_counter()
            accumulated: list[str] = []
            async for chunk_txt in self.llm.stream_generate(
                query=effective_query,
                chunks=reranked_chunks,
                sql_context=sql_context,
                history=hist,
                use_llm=use_llm,
                provider_override=provider_override,
            ):
                accumulated.append(chunk_txt)
                yield {"event": "delta", "data": {"content": chunk_txt}}
            timings["llm"] = round((perf_counter() - t_llm) * 1000, 2)

            full_answer = "".join(accumulated)
            latency_ms = round((perf_counter() - t0) * 1000, 2)
            timings["total"] = latency_ms
            active_provider = provider_override or (self.settings.llm_provider if use_llm else "extractive")
            active_model = (
                self.settings.ollama_llm_model
                if active_provider == "ollama"
                else (self.settings.deepseek_model if active_provider == "deepseek" else "grounded-extractive")
            )

            if use_cache and full_answer:
                await self.cache.set_json(
                    cache_key,
                    {
                        "trace_id": trace_id,
                        "query": query,
                        "rewritten_query": effective_query,
                        "did_rewrite": rw.did_rewrite,
                        "route": decision.route,
                        "route_reason": decision.reason,
                        "answer": full_answer,
                        "citations": citations,
                        "follow_up_questions": follow_ups,
                        "cache_hit": False,
                        "cache_match_type": "miss",
                        "semantic_similarity": 0.0,
                        "cache_backend": self.cache.backend_name,
                        "provider": active_provider,
                        "model": active_model,
                        "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                        "stage_timings_ms": timings,
                        "latency_ms": latency_ms,
                    },
                    query_vec=query_vec,
                    semantic_bucket=semantic_bucket,
                )
            await run_in_threadpool(
                self._log_query, trace_id, effective_query, decision.route, False, int(latency_ms), len(citations)
            )
            yield {
                "event": "done",
                "data": {
                    "latency_ms": latency_ms,
                    "cache_hit": False,
                    "cache_match_type": "miss",
                    "semantic_similarity": 0.0,
                    "stage_timings_ms": timings,
                    "follow_up_questions": follow_ups,
                },
            }
        finally:
            ACTIVE_STREAMS.dec()
