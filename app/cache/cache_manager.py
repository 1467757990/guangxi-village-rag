"""
Two-tier async cache manager with BOTH Exact Key Cache AND Vector Semantic Cache:
- Primary storage: Redis (when REDIS_URL is reachable)
- Automatic fallback: In-memory TTL LRU cache (zero-config local dev & unit tests)
- Semantic Cache: Matches paraphrased queries in the same intent bucket when cosine similarity >= threshold
  (prevents cross-entity false hits by isolating SQL/entity buckets!)
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from typing import Any

import numpy as np

from app.observability.metrics import CACHE_EVENTS


class CacheManager:
    def __init__(
        self,
        redis_url: str,
        ttl_seconds: int = 1800,
        enabled: bool = True,
        max_mem_items: int = 512,
        semantic_threshold: float = 0.94,
    ):
        self.redis_url = redis_url
        self.ttl_seconds = ttl_seconds
        self.enabled = enabled
        self.max_mem_items = max_mem_items
        self.semantic_threshold = semantic_threshold

        self._redis = None
        self._backend = "disabled" if not enabled else "memory"
        self._mem: OrderedDict[str, tuple[float, str]] = OrderedDict()
        # Semantic index entries: bucket -> list of (expires_at, query_vec, cache_key)
        self._semantic_entries: dict[str, list[tuple[float, np.ndarray, str]]] = {}

        self.hits = 0
        self.exact_hits = 0
        self.semantic_hits = 0
        self.misses = 0

    async def initialize(self) -> str:
        if not self.enabled:
            self._backend = "disabled"
            return self._backend
        try:
            import redis.asyncio as aioredis

            client = aioredis.from_url(self.redis_url, decode_responses=True, socket_connect_timeout=1.5)
            await client.ping()
            self._redis = client
            self._backend = "redis"
        except Exception:
            self._redis = None
            self._backend = "memory"
        return self._backend

    async def close(self) -> None:
        if self._redis is not None:
            try:
                await self._redis.aclose()
            except Exception:
                pass
            self._redis = None

    @property
    def backend_name(self) -> str:
        return self._backend

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / total, 4) if total > 0 else 0.0

    @staticmethod
    def make_key(prefix: str, query: str, extra: str = "") -> str:
        norm = " ".join(query.strip().lower().split())
        digest = hashlib.sha256(f"{norm}|{extra}".encode("utf-8")).hexdigest()[:24]
        return f"gxrag:{prefix}:{digest}"

    async def _raw_get(self, key: str) -> str | None:
        if self._redis is not None:
            try:
                return await self._redis.get(key)
            except Exception:
                return None
        entry = self._mem.get(key)
        if entry is not None:
            exp, val = entry
            if time.monotonic() < exp:
                self._mem.move_to_end(key)
                return val
            self._mem.pop(key, None)
        return None

    async def get_exact(self, key: str) -> dict[str, Any] | None:
        """Fast O(1) exact cache lookup without counting a miss (allows semantic fallback next)."""
        if not self.enabled:
            return None
        raw = await self._raw_get(key)
        if raw is None:
            return None
        try:
            data = json.loads(raw)
        except Exception:
            return None
        self.hits += 1
        self.exact_hits += 1
        CACHE_EVENTS.labels(result="hit").inc()
        return data

    async def get_semantic(
        self,
        query_vec: np.ndarray | None,
        semantic_bucket: str,
    ) -> tuple[dict[str, Any] | None, float]:
        """Vector semantic cache lookup inside an entity-isolated bucket. Counts hit or miss."""
        if not self.enabled:
            return None, 0.0
        if query_vec is not None and semantic_bucket:
            now = time.monotonic()
            bucket_items = self._semantic_entries.get(semantic_bucket, [])
            active = [(exp, vec, ckey) for exp, vec, ckey in bucket_items if exp > now]
            self._semantic_entries[semantic_bucket] = active

            best_sim = -1.0
            best_key = ""
            for _, vec, ckey in active:
                if vec.shape == query_vec.shape:
                    sim = float(np.dot(vec, query_vec))
                    if sim > best_sim:
                        best_sim = sim
                        best_key = ckey

            if best_key and best_sim >= self.semantic_threshold:
                sem_raw = await self._raw_get(best_key)
                if sem_raw is not None:
                    try:
                        data = json.loads(sem_raw)
                        self.hits += 1
                        self.semantic_hits += 1
                        CACHE_EVENTS.labels(result="hit").inc()
                        return data, round(best_sim, 4)
                    except Exception:
                        pass

        self.misses += 1
        CACHE_EVENTS.labels(result="miss").inc()
        return None, 0.0

    async def get_json(
        self,
        key: str,
        query_vec: np.ndarray | None = None,
        semantic_bucket: str = "",
    ) -> tuple[dict[str, Any] | None, str, float]:
        """Returns (payload_or_none, match_type['exact'|'semantic'|'miss'], similarity)."""
        if not self.enabled:
            return None, "miss", 0.0

        exact = await self.get_exact(key)
        if exact is not None:
            return exact, "exact", 1.0

        sem, sim = await self.get_semantic(query_vec, semantic_bucket)
        if sem is not None:
            return sem, "semantic", sim

        return None, "miss", 0.0

    async def set_json(
        self,
        key: str,
        value: dict[str, Any],
        ttl: int | None = None,
        query_vec: np.ndarray | None = None,
        semantic_bucket: str = "",
    ) -> None:
        if not self.enabled:
            return
        ttl_s = ttl or self.ttl_seconds
        raw = json.dumps(value, ensure_ascii=False)
        if self._redis is not None:
            try:
                await self._redis.setex(key, ttl_s, raw)
            except Exception:
                pass
        else:
            self._mem[key] = (time.monotonic() + ttl_s, raw)
            self._mem.move_to_end(key)
            while len(self._mem) > self.max_mem_items:
                self._mem.popitem(last=False)

        if query_vec is not None and semantic_bucket:
            bucket = self._semantic_entries.setdefault(semantic_bucket, [])
            bucket.append((time.monotonic() + ttl_s, query_vec.astype(np.float32), key))
            if len(bucket) > 64:
                self._semantic_entries[semantic_bucket] = bucket[-64:]

    async def clear(self) -> None:
        self._mem.clear()
        self._semantic_entries.clear()
        self.hits = 0
        self.exact_hits = 0
        self.semantic_hits = 0
        self.misses = 0
        if self._redis is not None:
            try:
                keys = await self._redis.keys("gxrag:*")
                if keys:
                    await self._redis.delete(*keys)
            except Exception:
                pass
