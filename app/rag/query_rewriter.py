"""
Multi-Turn Coreference Resolution & Query Rewriter.
Resolves follow-up questions like "它的宗祠和戏台有什么特点？" -> "全州县井头村的宗祠和戏台有什么特点？"
Uses fast LLM rewrite (Ollama qwen3.5 / DeepSeek) with deterministic entity-carryover fallback.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import httpx

from app.config import Settings, get_settings
from app.rag.sql_engine import CORRIDORS

COREF_MARKERS = (
    "它", "它们", "那里", "该村", "这个村", "这座村", "那座村", "这几个",
    "上面", "刚才", "两者", "它们之间", "有什么特点", "建筑特点呢", "在哪一页", "第几页",
)


@dataclass
class RewriteResult:
    original_query: str
    rewritten_query: str
    did_rewrite: bool
    resolved_entity: str = ""


def _extract_recent_entity(
    history: list[dict[str, str]],
    known_villages: set[str],
) -> str:
    """Finds the most recently mentioned village or corridor in recent conversation turns."""
    sorted_villages = sorted(known_villages, key=len, reverse=True)
    for msg in reversed(history[-6:]):
        txt = msg.get("content", "")
        for v in sorted_villages:
            if len(v) >= 2 and v in txt:
                return v
        for c in CORRIDORS:
            if c in txt:
                return c
    return ""


def _needs_coreference_resolution(query: str, known_villages: set[str]) -> bool:
    if any(m in query for m in COREF_MARKERS):
        return True
    # Short follow-up lacking any village or corridor name (e.g. "建筑格局呢？", "属于哪个朝代？")
    has_entity = any(len(v) >= 2 and v in query for v in known_villages) or any(c in query for c in CORRIDORS)
    return (not has_entity) and len(query.strip()) <= 18


async def rewrite_query_multiturn(
    query: str,
    history: list[dict[str, str]],
    known_villages: set[str],
    settings: Settings | None = None,
    use_llm: bool = True,
) -> RewriteResult:
    cfg = settings or get_settings()
    clean_q = query.strip()
    if not history or not cfg.enable_query_rewrite:
        return RewriteResult(original_query=clean_q, rewritten_query=clean_q, did_rewrite=False)

    if not _needs_coreference_resolution(clean_q, known_villages):
        return RewriteResult(original_query=clean_q, rewritten_query=clean_q, did_rewrite=False)

    recent_entity = _extract_recent_entity(history, known_villages)

    # Fast-path (<0.1ms): unambiguous single-entity pronoun replacement avoids a 1.5s extra LLM round-trip!
    explicit_pronouns = ("它们", "它", "那里", "该村", "这个村", "这座村", "那座村")
    if recent_entity and any(p in clean_q for p in explicit_pronouns):
        replaced = clean_q
        for pron in explicit_pronouns:
            if pron in replaced:
                replaced = replaced.replace(pron, recent_entity, 1)
                break
        if replaced != clean_q:
            return RewriteResult(
                original_query=clean_q,
                rewritten_query=replaced,
                did_rewrite=True,
                resolved_entity=recent_entity,
            )

    # Try fast LLM rewrite only for ambiguous follow-ups when enabled
    if use_llm:
        recent_ctx = "\n".join(
            f"{'用户' if m.get('role') == 'user' else '助手'}：{m.get('content', '')[:180]}"
            for m in history[-4:]
        )
        prompt = (
            "你是一个检索查询改写器。请根据最近对话，把用户当前的追问改写成一个**独立、完整、无代词指代**的中文检索问句。\n"
            "只输出改写后的问句本身，不要解释、不要加引号、不要回答问题。\n\n"
            f"最近对话：\n{recent_ctx}\n\n"
            f"当前追问：{clean_q}\n"
            "独立检索问句："
        )
        try:
            if cfg.llm_provider == "ollama":
                url = cfg.ollama_base_url.rstrip("/") + "/api/chat"
                async with httpx.AsyncClient(timeout=8.0) as client:
                    resp = await client.post(
                        url,
                        json={
                            "model": cfg.ollama_llm_model,
                            "messages": [{"role": "user", "content": prompt}],
                            "stream": False,
                            "think": False,
                            "options": {"temperature": 0.0, "num_predict": 80},
                        },
                    )
                    resp.raise_for_status()
                    rewritten = resp.json()["message"]["content"].strip()
            elif cfg.llm_provider == "deepseek" and cfg.deepseek_api_key:
                url = cfg.deepseek_base_url.rstrip("/") + "/chat/completions"
                async with httpx.AsyncClient(timeout=8.0) as client:
                    resp = await client.post(
                        url,
                        headers={"Authorization": f"Bearer {cfg.deepseek_api_key}"},
                        json={
                            "model": cfg.deepseek_model,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.0,
                            "max_tokens": 80,
                        },
                    )
                    resp.raise_for_status()
                    rewritten = resp.json()["choices"][0]["message"]["content"].strip()
            else:
                rewritten = ""

            rewritten = re.sub(r'^["「『]|["」』]$', "", rewritten).splitlines()[0].strip()
            if rewritten and 4 <= len(rewritten) <= 120 and rewritten != clean_q:
                return RewriteResult(
                    original_query=clean_q,
                    rewritten_query=rewritten,
                    did_rewrite=True,
                    resolved_entity=recent_entity,
                )
        except Exception:
            pass

    # Deterministic fallback: substitute pronoun or prepend most recent village/corridor
    if recent_entity:
        replaced = clean_q
        for pron in ("它们", "它", "那里", "该村", "这个村", "这座村", "那座村"):
            if pron in replaced:
                replaced = replaced.replace(pron, recent_entity)
                break
        if replaced == clean_q:
            replaced = f"{recent_entity}的{clean_q}"
        return RewriteResult(
            original_query=clean_q,
            rewritten_query=replaced,
            did_rewrite=True,
            resolved_entity=recent_entity,
        )

    return RewriteResult(original_query=clean_q, rewritten_query=clean_q, did_rewrite=False)
