"""
3-Phase Async Concurrency Load Benchmark against Live FastAPI + Real Redis + RTX 5090 Embeddings:
1. Cold (No Cache): Full Dual-Engine + BM25 + qwen3-embedding:8b Dense + RRF + Rerank
2. Warm Redis Exact Cache: Identical hot queries hitting O(1) Redis exact cache
3. Warm Redis Semantic Cache: Paraphrased queries hitting Vector Semantic Cache in Redis!

Run against a live uvicorn server:
    python3 benchmark/run_benchmark.py --url http://127.0.0.1:8000 --requests 300 --concurrency 30
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

import httpx
import numpy as np

QUERIES = [
    "三册书一共收录了多少个传统村落？",
    "桂林市全州县有哪些传统村落？",
    "井头村在哪一册第几页？",
    "黔桂古道侗族干栏建筑和鼓楼有什么特点？",
    "潇贺古道湘赣式民居的天井布局特征是什么？",
    "北海涠洲岛盛塘村的选址和防台风砌筑有什么特色？",
    "西江黄金水道清末民居的三间两廊有什么特点？",
    "南宁市扬美村的魁星楼和门楼有哪些特征？",
    "富川朝东镇岔山村为什么属于商贸主导型村庄？",
    "湘桂古道的地理格局三山夹两谷指哪三条山脉？",
]

PARAPHRASED_QUERIES = [
    "三册书总共收录了多少个传统村落？",
    "桂林全州县有哪些传统村落？",
    "井头村收录在哪一册第几页？",
    "黔桂古道侗族干栏建筑与鼓楼有哪些特点？",
    "潇贺古道湘赣式民居的天井平面布局有什么特征？",
    "北海涠洲岛盛塘村选址和防台风砌筑有哪些特色？",
    "西江黄金水道清末民居的三间两廊有哪些特点？",
    "南宁扬美村的魁星楼与门楼有什么特征？",
    "富川朝东镇岔山村为何属于商贸主导型村庄？",
    "湘桂古道三山夹两谷地理格局指哪三条山脉？",
]


async def run_phase(
    base_url: str,
    total_requests: int,
    concurrency: int,
    use_cache: bool,
    queries: list[str],
    mode_name: str,
    warmup_queries: list[str] | None = None,
) -> dict[str, object]:
    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    exact_hits = 0
    semantic_hits = 0
    errors = 0

    async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
        if warmup_queries:
            for q in warmup_queries:
                await client.post("/api/v1/chat", json={"query": q, "top_k": 5, "use_cache": True, "use_llm": False})

        async def worker(i: int) -> None:
            nonlocal exact_hits, semantic_hits, errors
            q = queries[i % len(queries)]
            async with sem:
                t0 = perf_counter()
                try:
                    resp = await client.post(
                        "/api/v1/chat",
                        json={"query": q, "top_k": 5, "use_cache": use_cache, "use_llm": False},
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        mtype = data.get("cache_match_type", "miss")
                        if mtype == "exact":
                            exact_hits += 1
                        elif mtype == "semantic":
                            semantic_hits += 1
                        latencies.append((perf_counter() - t0) * 1000)
                    else:
                        errors += 1
                except Exception:
                    errors += 1

        t_start = perf_counter()
        await asyncio.gather(*(worker(i) for i in range(total_requests)))
        elapsed = perf_counter() - t_start

    arr = np.array(latencies) if latencies else np.array([0.0])
    total_hits = exact_hits + semantic_hits
    return {
        "mode": mode_name,
        "total_requests": total_requests,
        "concurrency": concurrency,
        "errors": errors,
        "elapsed_s": round(elapsed, 3),
        "qps": round(len(latencies) / max(elapsed, 0.001), 1),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "cache_hit_rate_pct": round(total_hits / max(1, len(latencies)) * 100, 1),
        "exact_hits": exact_hits,
        "semantic_hits": semantic_hits,
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--concurrency", type=int, default=30)
    args = parser.parse_args()

    async with httpx.AsyncClient(base_url=args.url, timeout=10.0) as client:
        health = (await client.get("/health")).json()

    # Phase 1: Cold no-cache (fewer requests if using remote 5090 embedding so it finishes cleanly)
    cold = await run_phase(
        args.url, min(args.requests, 100), min(args.concurrency, 16),
        use_cache=False, queries=QUERIES, mode_name="no_cache_cold",
    )
    # Phase 2: Warm Redis Exact Cache
    warm_exact = await run_phase(
        args.url, args.requests, args.concurrency,
        use_cache=True, queries=QUERIES, mode_name="redis_exact_cache", warmup_queries=QUERIES,
    )
    # Phase 3: Paraphrased queries hitting Semantic Cache (first pass hits semantic cache!)
    warm_sem = await run_phase(
        args.url, len(PARAPHRASED_QUERIES), 5,
        use_cache=True, queries=PARAPHRASED_QUERIES, mode_name="redis_semantic_cache_paraphrase",
    )

    speedup_qps = round(warm_exact["qps"] / max(cold["qps"], 0.1), 2)
    p99_drop_pct = round((1.0 - warm_exact["p99_ms"] / max(cold["p99_ms"], 0.01)) * 100, 1)

    report = {
        "server_health": {
            "cache_backend": health.get("cache_backend"),
            "embedding_model": health.get("embedding_model"),
            "vector_store_backend": health.get("vector_store_backend"),
            "chunks_count": health.get("chunks_count"),
        },
        "no_cache_cold": cold,
        "redis_exact_cache": warm_exact,
        "redis_semantic_cache_paraphrase": warm_sem,
        "qps_speedup_x": speedup_qps,
        "p99_latency_reduction_pct": p99_drop_pct,
    }
    out = Path(__file__).resolve().parent / "latest_benchmark.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
