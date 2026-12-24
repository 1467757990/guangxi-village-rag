from datetime import datetime, timezone
from sqlalchemy import DateTime, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Village(Base):
    """Structured traditional village metadata extracted from the 3 Guangxi Traditional Village volumes."""

    __tablename__ = "villages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120), index=True, nullable=False)
    full_label: Mapped[str] = mapped_column(String(220), nullable=False)
    corridor: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    volume: Mapped[str] = mapped_column(String(16), index=True, nullable=False)  # 上册 | 中册 | 下册
    city: Mapped[str] = mapped_column(String(48), index=True, default="")
    county: Mapped[str] = mapped_column(String(64), index=True, default="")
    town: Mapped[str] = mapped_column(String(64), default="")
    ethnic_groups: Mapped[str] = mapped_column(String(120), index=True, default="")  # comma-separated
    dynasty: Mapped[str] = mapped_column(String(64), index=True, default="")
    architecture_tags: Mapped[str] = mapped_column(String(256), default="")  # comma-separated
    start_page: Mapped[int] = mapped_column(Integer, default=1)
    end_page: Mapped[int] = mapped_column(Integer, default=1)
    summary: Mapped[str] = mapped_column(Text, default="")


class PassageChunk(Base):
    """Contextualized passage chunk for Hybrid BM25 + Dense Vector retrieval."""

    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    chunk_uid: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    volume: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    corridor: Mapped[str] = mapped_column(String(64), index=True, default="")
    chapter: Mapped[str] = mapped_column(String(128), default="")
    village_name: Mapped[str] = mapped_column(String(120), index=True, default="")
    city: Mapped[str] = mapped_column(String(48), index=True, default="")
    page: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    contextual_header: Mapped[str] = mapped_column(String(256), default="")


class QueryLog(Base):
    """Audit and telemetry log for production evaluation & bad-case replay."""

    __tablename__ = "query_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    query: Mapped[str] = mapped_column(Text, nullable=False)
    route: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    cache_hit: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    citation_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
