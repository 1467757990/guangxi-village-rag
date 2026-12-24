"""
Dual-Engine Intent Router:
Decides whether a user query should take:
- `sql_exact`      : Pure structured database lookup (zero hallucination, <1ms)
- `hybrid_sql_rag` : Structured village/corridor filtering + Hybrid BM25/Vector RAG + Rerank
- `hybrid_rag`     : Broad architectural analysis / cross-corridor comparison via Hybrid RAG + Rerank
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from app.rag.sql_engine import ExtractedFilters, extract_sql_filters

RouteKind = Literal["sql_exact", "hybrid_sql_rag", "hybrid_rag"]

DEEP_ANALYSIS_KEYWORDS = (
    "特点", "特征", "特色", "区别", "差异", "对比", "比较", "为什么", "如何", "怎么",
    "形制", "格局", "选址", "构造", "工艺", "布局", "智慧", "保护", "演变",
    "排水", "防风", "防潮", "风貌", "原因", "介绍", "详细", "分析",
    "风格", "相近", "相似", "类似", "推荐", "还有哪些", "除此之外", "除了",
    "历史", "沿革", "文化", "故事", "宗祠", "祠堂", "戏台", "鼓楼", "风雨桥",
    "民居", "山墙", "天井", "围屋", "吊脚楼", "木构", "书院", "炮楼",
)

SIMILAR_OR_OTHER_MARKERS = ("还有哪些", "相近", "相似", "类似", "除此之外", "除了")


@dataclass
class RouteDecision:
    route: RouteKind
    reason: str
    filters: ExtractedFilters


def route_query(
    query: str,
    known_villages: set[str],
    known_counties: set[str],
) -> RouteDecision:
    filters = extract_sql_filters(query, known_villages, known_counties)
    has_structured_filter = any(
        [
            filters.corridor,
            filters.city,
            filters.county,
            filters.ethnic,
            filters.dynasty,
            filters.arch_tag,
            filters.village_name,
            filters.volume,
        ]
    )
    needs_deep_prose = any(k in query for k in DEEP_ANALYSIS_KEYWORDS)
    asks_similar_others = any(k in query for k in SIMILAR_OR_OTHER_MARKERS)

    # 0. Comparative / "other villages similar to X" queries must NOT filter SQL to only X!
    if asks_similar_others and filters.village_name:
        ref_v = filters.village_name
        filters.village_name = None
        return RouteDecision(
            route="hybrid_sql_rag" if (filters.corridor or filters.city or filters.ethnic) else "hybrid_rag",
            reason=f"命中同风格/拓展村落对比意图（参考村落：{ref_v}），放开单村过滤并执行混合检索与通道联动",
            filters=filters,
        )

    # 1. Exact SQL route: counts, page/volume lookups, or pure village listing queries
    if filters.is_count_query or filters.is_page_lookup:
        return RouteDecision(
            route="sql_exact",
            reason="命中精确统计/页码查询意图，路由至关系型数据库精确检索（零幻觉）",
            filters=filters,
        )
    if filters.is_list_query and has_structured_filter and not needs_deep_prose:
        return RouteDecision(
            route="sql_exact",
            reason="命中结构化条件列表查询意图，路由至关系型数据库精确过滤",
            filters=filters,
        )

    # 2. Hybrid SQL + RAG route: mentions specific corridor/city/village AND asks deep analysis
    if has_structured_filter:
        return RouteDecision(
            route="hybrid_sql_rag",
            reason=f"命中结构化实体/区域({','.join(filters.matched_terms[:3])})，执行 SQL 元数据增强 + 混合检索重排",
            filters=filters,
        )

    # 3. General Hybrid RAG route
    return RouteDecision(
        route="hybrid_rag",
        reason="开放式传统建筑知识/跨区域分析，执行 BM25 + 向量 RRF 混合检索与重排",
        filters=filters,
    )
