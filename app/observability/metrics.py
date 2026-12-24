"""Prometheus observability metrics for production monitoring & Grafana dashboards."""

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

REQUESTS_TOTAL = Counter(
    "rag_requests_total",
    "Total HTTP requests handled by the RAG service",
    ["endpoint", "route", "status"],
)

REQUEST_LATENCY = Histogram(
    "rag_request_latency_seconds",
    "End-to-end request latency in seconds",
    ["endpoint", "route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

RETRIEVAL_LATENCY = Histogram(
    "rag_retrieval_latency_seconds",
    "Per-stage retrieval latency in seconds",
    ["stage"],
    buckets=(0.001, 0.003, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)

CACHE_EVENTS = Counter(
    "rag_cache_events_total",
    "Cache lookup outcomes (hit/miss)",
    ["result"],
)

LLM_TOKENS_TOTAL = Counter(
    "rag_llm_tokens_total",
    "LLM token usage tracked by provider and token type",
    ["provider", "token_type"],
)

ACTIVE_STREAMS = Gauge(
    "rag_active_sse_streams",
    "Current number of active SSE streaming responses",
)


def render_prometheus_metrics() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
