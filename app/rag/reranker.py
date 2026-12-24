"""
Two-Stage Reranker:
1. Fast Multi-Signal Reranker (<2ms): RRF fusion + exact entity/corridor alignment + architecture term coverage + diversity
2. Neural Listwise LLM Reranker (optional / toggleable): Calls RTX 5090 `qwen3.5:latest` or DeepSeek to score
   top candidates 0-10 in JSON and blends neural relevance with structural signals.
"""

from __future__ import annotations

import json
import re
from time import perf_counter

import httpx

from app.config import Settings, get_settings
from app.observability.metrics import RETRIEVAL_LATENCY
from app.rag.retriever import RetrievedChunk
from app.rag.sql_engine import ExtractedFilters
from app.rag.tokenizer import DOMAIN_TERMS, tokenize_zh


def rerank_candidates(
    query: str,
    candidates: list[RetrievedChunk],
    filters: ExtractedFilters | None = None,
    top_n: int = 5,
) -> list[RetrievedChunk]:
    t0 = perf_counter()
    if not candidates:
        return []

    q_tokens = set(tokenize_zh(query))
    q_domain_terms = [t for t in DOMAIN_TERMS if t in query]
    max_rrf = max((c.rrf_score for c in candidates), default=1.0) or 1.0

    scored: list[RetrievedChunk] = []
    for c in candidates:
        base = c.rrf_score / max_rrf
        full_text = f"{c.contextual_header} {c.content}"

        entity_bonus = 0.0
        if filters:
            if filters.village_name and (
                filters.village_name in c.village_name or filters.village_name in c.content
            ):
                entity_bonus += 0.45
            if filters.corridor and c.corridor == filters.corridor:
                entity_bonus += 0.20
            if filters.city and c.city == filters.city:
                entity_bonus += 0.15
            if filters.arch_tag and filters.arch_tag in full_text:
                entity_bonus += 0.22

        domain_hits = sum(1 for t in q_domain_terms if t in full_text)
        domain_bonus = (domain_hits / len(q_domain_terms)) * 0.28 if q_domain_terms else 0.0

        doc_tokens = set(tokenize_zh(full_text))
        overlap = len(q_tokens & doc_tokens) / max(1, len(q_tokens))

        is_caption_heavy = c.content.count("图") >= 4 and len(c.content) < 160
        penalty = -0.25 if is_caption_heavy else 0.0

        c.rerank_score = round(base * 0.55 + entity_bonus + domain_bonus + overlap * 0.25 + penalty, 4)
        scored.append(c)

    scored.sort(key=lambda x: x.rerank_score, reverse=True)

    selected: list[RetrievedChunk] = []
    page_counts: dict[tuple[str, int], int] = {}
    for c in scored:
        key = (c.volume, c.page)
        if page_counts.get(key, 0) >= 2:
            continue
        selected.append(c)
        page_counts[key] = page_counts.get(key, 0) + 1
        if len(selected) >= top_n:
            break

    RETRIEVAL_LATENCY.labels(stage="rerank").observe(perf_counter() - t0)
    return selected


async def rerank_with_neural_llm(
    query: str,
    candidates: list[RetrievedChunk],
    filters: ExtractedFilters | None = None,
    top_n: int = 5,
    settings: Settings | None = None,
) -> list[RetrievedChunk]:
    """
    Neural listwise reranking using RTX 5090 `qwen3.5:latest` (think=false) or DeepSeek.
    Pre-filters to top 10 via fast reranker, scores each passage 0-10, and blends scores safely.
    """
    t0 = perf_counter()
    cfg = settings or get_settings()
    pre = rerank_candidates(query, candidates, filters=filters, top_n=min(10, len(candidates)))
    if len(pre) <= 1:
        return pre

    passages_block = "\n".join(
        f"[{i}] {c.contextual_header}: {c.content[:220].replace(chr(10), ' ')}"
        for i, c in enumerate(pre)
    )
    prompt = (
        f"问题：{query}\n\n"
        "请为下方每个候选文献片段与问题的直接相关性打分（0到10整数，10=直接回答核心问题，0=无关）。\n"
        '仅输出严格 JSON 对象，格式如 {"scores": [9, 7, 3, ...]}，长度必须等于候选数量。\n\n'
        f"{passages_block}"
    )

    try:
        if cfg.llm_provider == "ollama":
            url = cfg.ollama_base_url.rstrip("/") + "/api/chat"
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(
                    url,
                    json={
                        "model": cfg.ollama_llm_model,
                        "messages": [{"role": "user", "content": prompt}],
                        "stream": False,
                        "think": False,
                        "format": "json",
                        "options": {"temperature": 0.0, "num_predict": 120},
                    },
                )
                resp.raise_for_status()
                raw = resp.json()["message"]["content"]
        elif cfg.llm_provider == "deepseek" and cfg.deepseek_api_key:
            url = cfg.deepseek_base_url.rstrip("/") + "/chat/completions"
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {cfg.deepseek_api_key}"},
                    json={
                        "model": cfg.deepseek_model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.0,
                        "max_tokens": 120,
                        "response_format": {"type": "json_object"},
                    },
                )
                resp.raise_for_status()
                raw = resp.json()["choices"][0]["message"]["content"]
        else:
            return pre[:top_n]

        m = re.search(r"\{.*\}", raw, re.DOTALL)
        parsed = json.loads(m.group(0) if m else raw)
        scores = parsed.get("scores", [])
        if isinstance(scores, list) and len(scores) == len(pre):
            for c, s in zip(pre, scores):
                neural = max(0.0, min(10.0, float(s))) / 10.0
                c.rerank_score = round(neural * 0.7 + min(1.0, c.rerank_score) * 0.3, 4)
            pre.sort(key=lambda x: x.rerank_score, reverse=True)
    except Exception:
        pass

    RETRIEVAL_LATENCY.labels(stage="neural_rerank").observe(perf_counter() - t0)
    return pre[:top_n]
