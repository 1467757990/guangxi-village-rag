from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=800, description="用户问题")
    history: list[ChatMessage] = Field(default_factory=list, max_length=12, description="多轮对话上下文（用于指代消解与追问）")
    top_k: int = Field(default=5, ge=1, le=15, description="重排后保留的证据条数")
    use_cache: bool = Field(default=True, description="是否启用 Redis/语义缓存")
    use_llm: bool = Field(default=True, description="是否调用 LLM 生成（关闭则使用零延迟循证摘录）")
    use_llm_rerank: bool = Field(default=False, description="是否启用二阶段神经精排（RTX 5090 Qwen3.5 / DeepSeek）")
    provider: str | None = Field(default=None, description="可选覆盖 LLM provider: ollama | deepseek | extractive")


class CitationItem(BaseModel):
    index: int
    source_type: str
    volume: str
    corridor: str
    village_name: str
    page: int
    header: str
    excerpt: str
    scores: dict[str, float]


class ChatResponse(BaseModel):
    trace_id: str
    query: str
    rewritten_query: str
    did_rewrite: bool
    route: str
    route_reason: str
    answer: str
    citations: list[CitationItem]
    follow_up_questions: list[str]
    cache_hit: bool
    cache_match_type: str
    semantic_similarity: float
    cache_backend: str
    provider: str
    model: str
    usage: dict[str, int]
    stage_timings_ms: dict[str, float]
    latency_ms: float


class VillageItem(BaseModel):
    id: int
    name: str
    full_label: str
    corridor: str
    volume: str
    city: str
    county: str
    town: str
    ethnic_groups: str
    dynasty: str
    architecture_tags: str
    start_page: int
    end_page: int
    summary: str


class VillagesResponse(BaseModel):
    total: int
    items: list[VillageItem]


class HealthResponse(BaseModel):
    status: str
    villages_count: int
    chunks_count: int
    index_loaded: bool
    embedding_backend: str
    embedding_model: str
    vector_store_backend: str
    cache_backend: str
    llm_provider: str
    otel_enabled: bool


class StatsResponse(BaseModel):
    villages_total: int
    chunks_total: int
    corridors: list[dict[str, Any]]
    embedding_backend: str
    embedding_model: str
    embedding_dim: int
    vector_store_backend: str
    cache_backend: str
    cache_hits: int
    exact_hits: int
    semantic_hits: int
    cache_misses: int
    cache_hit_rate: float
    otel_enabled: bool
    recent_queries: list[dict[str, Any]]
