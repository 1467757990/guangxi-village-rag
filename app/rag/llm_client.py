"""
Unified Async LLM Client supporting:
1. RTX 5090 Ollama (/api/chat with `think: false` for snappy sub-second TTFT streaming!)
2. DeepSeek API (OpenAI-compatible /chat/completions + SSE streaming)
3. Deterministic Grounded Extractive Synthesizer (instant zero-cost fallback for offline CI & load tests)
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

from app.config import Settings, get_settings
from app.observability.metrics import LLM_TOKENS_TOTAL
from app.rag.retriever import RetrievedChunk

SYSTEM_PROMPT = """你是「桂村智库」，一位温润专业、严谨可信的广西传统村落与乡土建筑研学助手。
回答原则：
1. 严格依据下方提供的《广西传统村落》（上/中/下册）文献证据与结构化数据库记录作答，绝不编造不存在的村落、年份、尺寸或形制。
2. 每个关键事实后自然标注出处编号，例如 [1]、[2]，方便用户点击查阅原书页码。
3. 如果检索证据中未明确提及某项细节，坦诚告知用户「书库现有片段未明确记载该项细节」。
4. 表达简洁凝练、层次分明（常规问题控制在 220–420 字以内，善用要点与加粗），让读者一眼看清重点、轻松读懂广西传统村落的营造智慧。"""


@dataclass
class GenerationResult:
    answer: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


def build_grounded_prompt(
    query: str,
    chunks: list[RetrievedChunk],
    sql_context: str = "",
    history: list[dict[str, str]] | None = None,
) -> str:
    parts: list[str] = []
    if history:
        recent = history[-4:]
        hist_str = "\n".join(
            f"{'用户' if m.get('role') == 'user' else '助手'}：{m.get('content', '')[:160]}"
            for m in recent
        )
        parts.append(f"【最近对话背景】\n{hist_str}\n")

    parts.append(f"当前问题：{query}\n")
    if sql_context:
        parts.append(f"【结构化村落数据库精确记录】\n{sql_context}\n")
    if chunks:
        parts.append("【原书文献检索证据（按相关性精排）】")
        for idx, c in enumerate(chunks, start=1):
            parts.append(f"[{idx}] {c.contextual_header}\n{c.content[:360]}\n")
    parts.append("请综合以上证据给出清晰、有温度且严格可溯源的中文回答（使用 [1][2] 标注引用）：")
    return "\n".join(parts)


def build_extractive_answer(query: str, chunks: list[RetrievedChunk], sql_context: str = "") -> str:
    lines: list[str] = []
    if sql_context:
        lines.append("### 书库精确查询结果\n" + sql_context)
    if chunks:
        lines.append("### 原书文献核心摘录")
        for idx, c in enumerate(chunks[:4], start=1):
            snippet = c.content.replace("\n", " ").strip()
            if len(snippet) > 190:
                snippet = snippet[:190] + "…"
            lines.append(f"- **[{idx}] {c.contextual_header}**：{snippet}")
    if not lines:
        return f"未在《广西传统村落》三册书库中找到与「{query}」直接相关的记录，您可以换一个村落名、文化通道或建筑构件关键词试试。"
    return "\n\n".join(lines)


class LLMClient:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=5.0, read=60.0, write=15.0, pool=10.0),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    def _resolve_provider(self, override_provider: str | None = None) -> str:
        provider = (override_provider or self.settings.llm_provider).lower()
        if provider == "deepseek" and self.settings.deepseek_api_key:
            return "deepseek"
        if provider == "ollama" and self.settings.ollama_base_url:
            return "ollama"
        return "extractive"

    async def generate(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        sql_context: str = "",
        history: list[dict[str, str]] | None = None,
        use_llm: bool = True,
        provider_override: str | None = None,
    ) -> GenerationResult:
        if not use_llm:
            return GenerationResult(
                answer=build_extractive_answer(query, chunks, sql_context),
                provider="extractive",
                model="grounded-extractive",
            )

        provider = self._resolve_provider(provider_override)
        if provider == "extractive":
            return GenerationResult(
                answer=build_extractive_answer(query, chunks, sql_context),
                provider="extractive",
                model="grounded-extractive",
            )

        user_prompt = build_grounded_prompt(query, chunks, sql_context, history=history)

        try:
            if provider == "ollama":
                url = self.settings.ollama_base_url.rstrip("/") + "/api/chat"
                model = self.settings.ollama_llm_model
                resp = await self._http.post(
                    url,
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                        "stream": False,
                        "think": False,
                        "keep_alive": "30m",
                        "options": {"temperature": 0.2, "num_predict": 560},
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                text = data["message"]["content"].strip()
                pt = int(data.get("prompt_eval_count", 0))
                ct = int(data.get("eval_count", 0))
            else:
                url = self.settings.deepseek_base_url.rstrip("/") + "/chat/completions"
                model = self.settings.deepseek_model
                resp = await self._http.post(
                    url,
                    headers={
                        "Authorization": f"Bearer {self.settings.deepseek_api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": 0.2,
                        "max_tokens": 600,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                text = data["choices"][0]["message"]["content"].strip()
                usage = data.get("usage") or {}
                pt = int(usage.get("prompt_tokens", 0))
                ct = int(usage.get("completion_tokens", 0))

            if pt:
                LLM_TOKENS_TOTAL.labels(provider=provider, token_type="prompt").inc(pt)
            if ct:
                LLM_TOKENS_TOTAL.labels(provider=provider, token_type="completion").inc(ct)

            return GenerationResult(
                answer=text,
                provider=provider,
                model=model,
                prompt_tokens=pt,
                completion_tokens=ct,
            )
        except Exception:
            return GenerationResult(
                answer=build_extractive_answer(query, chunks, sql_context)
                + "\n\n> *提示：当前推理服务暂不可达，已自动为您呈现原书循证摘录。*",
                provider="extractive_fallback",
                model="grounded-extractive",
            )

    async def stream_generate(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        sql_context: str = "",
        history: list[dict[str, str]] | None = None,
        use_llm: bool = True,
        provider_override: str | None = None,
    ) -> AsyncIterator[str]:
        if not use_llm:
            text = build_extractive_answer(query, chunks, sql_context)
            for i in range(0, len(text), 24):
                yield text[i : i + 24]
            return

        provider = self._resolve_provider(provider_override)
        if provider == "extractive":
            text = build_extractive_answer(query, chunks, sql_context)
            for i in range(0, len(text), 24):
                yield text[i : i + 24]
            return

        user_prompt = build_grounded_prompt(query, chunks, sql_context, history=history)

        try:
            if provider == "ollama":
                url = self.settings.ollama_base_url.rstrip("/") + "/api/chat"
                model = self.settings.ollama_llm_model
                async with self._http.stream(
                    "POST",
                    url,
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                        "stream": True,
                        "think": False,
                        "keep_alive": "30m",
                        "options": {"temperature": 0.2, "num_predict": 560},
                    },
                ) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            evt = json.loads(line)
                            delta = (evt.get("message") or {}).get("content")
                            if delta:
                                yield delta
                            if evt.get("done"):
                                pt = int(evt.get("prompt_eval_count", 0))
                                ct = int(evt.get("eval_count", 0))
                                if pt:
                                    LLM_TOKENS_TOTAL.labels(provider="ollama", token_type="prompt").inc(pt)
                                if ct:
                                    LLM_TOKENS_TOTAL.labels(provider="ollama", token_type="completion").inc(ct)
                                break
                        except Exception:
                            continue
                return

            # DeepSeek / OpenAI-compatible SSE stream
            url = self.settings.deepseek_base_url.rstrip("/") + "/chat/completions"
            model = self.settings.deepseek_model
            async with self._http.stream(
                "POST",
                url,
                headers={
                    "Authorization": f"Bearer {self.settings.deepseek_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0.2,
                    "max_tokens": 600,
                    "stream": True,
                },
            ) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if raw == "[DONE]":
                            break
                        try:
                            evt = json.loads(raw)
                            delta = evt["choices"][0].get("delta", {}).get("content")
                            if delta:
                                yield delta
                        except Exception:
                            continue
        except Exception:
            fallback = (
                build_extractive_answer(query, chunks, sql_context)
                + "\n\n> *提示：上游模型流式连接暂不可用，已自动为您呈现原书循证摘录。*"
            )
            for i in range(0, len(fallback), 32):
                yield fallback[i : i + 32]
