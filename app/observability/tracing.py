"""
OpenTelemetry Tracing + optional LangFuse Trace Hook for end-to-end RAG observability.
Works with `opentelemetry-api` out of the box and auto-configures `TracerProvider` when `opentelemetry-sdk` is installed.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

try:
    from opentelemetry import trace as otel_trace

    try:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider

        _provider = TracerProvider(resource=Resource.create({"service.name": "guangxi-village-rag"}))
        otel_trace.set_tracer_provider(_provider)
    except Exception:
        pass

    _tracer = otel_trace.get_tracer("guangxi.village.rag")
    OTEL_AVAILABLE = True
except Exception:
    _tracer = None
    OTEL_AVAILABLE = False


@contextmanager
def trace_span(name: str, attributes: dict[str, Any] | None = None) -> Iterator[Any]:
    if _tracer is None:
        yield None
        return
    with _tracer.start_as_current_span(name) as span:
        if attributes:
            for k, v in attributes.items():
                if v is not None:
                    span.set_attribute(k, str(v) if not isinstance(v, (bool, int, float)) else v)
        yield span
