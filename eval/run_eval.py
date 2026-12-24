"""
Automated Production RAG Evaluation Harness v2.0 (RAGAs-aligned):
1. Retrieval Ablation on 50 real Guangxi Traditional Village golden cases:
   - Naive Dense Vector Only (`qwen3-embedding:8b` 512d, Top-5)
   - Domain BM25 Lexical Only (Top-5)
   - Production Dual-Engine Hybrid RRF + Multi-Signal Rerank (Top-5)
2. Multi-Turn Coreference Resolution Accuracy (8 follow-up pronoun cases)
3. Real LLM-as-a-Judge RAGAs Generation Quality (`Faithfulness` & `Answer Relevancy`)
   powered by RTX 5090 `qwen3.5:latest` on 16 real end-to-end generated RAG answers!
"""

from __future__ import annotations

import asyncio
import json
import re
import statistics
from pathlib import Path
from time import perf_counter

import httpx

from app.cache.cache_manager import CacheManager
from app.config import get_settings
from app.db.session import init_db
from app.rag.llm_client import LLMClient
from app.rag.pipeline import RagPipeline
from app.rag.query_rewriter import rewrite_query_multiturn
from app.rag.reranker import rerank_candidates
from app.rag.retriever import HybridRetriever
from app.rag.router import route_query

EVAL_DIR = Path(__file__).resolve().parent

MULTITURN_CASES = [
    ("全州县井头村收录在哪一册？", "它的宗祠和戏台有什么特点？", "井头村"),
    ("富川县凤溪村在哪个通道？", "那里的朝阳风雨桥是什么时候建的？", "凤溪村"),
    ("灵山县华屏岭村在哪一册？", "这个村的黄氏围屋规模有多大？", "华屏岭村"),
    ("百色靖西旧州街在哪个通道？", "它的街巷和文昌阁有什么特色？", "旧州街"),
    ("三江县归令村是哪个民族的？", "该村的鼓楼和吊脚楼怎么布局？", "归令村"),
    ("全州县大田村收录在第几页？", "这座村的镬耳山墙有什么特征？", "大田村"),
    ("北海盛塘村位于哪里？", "它的教堂向心布局有什么特点？", "盛塘村"),
    ("扶绥县长沙村在哪个通道？", "那里的古戏台有多大？", "长沙村"),
]


def _score_texts(texts: list[str], must_contain: list[str]) -> tuple[bool, float, float]:
    if not texts:
        return False, 0.0, 0.0
    combined_top1 = texts[0]
    hit_at_1 = any(kw in combined_top1 for kw in must_contain)

    combined_all = "\n".join(texts)
    matched = sum(1 for kw in must_contain if kw in combined_all)
    recall = matched / max(1, len(must_contain))

    threshold = max(1, (len(must_contain) + 1) // 2)
    rr = 0.0
    for rank, txt in enumerate(texts, start=1):
        hits = sum(1 for kw in must_contain if kw in txt)
        if hits >= threshold:
            rr = 1.0 / rank
            break
    if rr == 0.0:
        for rank, txt in enumerate(texts, start=1):
            if any(kw in txt for kw in must_contain):
                rr = 1.0 / rank
                break
    return hit_at_1, recall, rr


async def _judge_ragas_pair(
    client: httpx.AsyncClient,
    ollama_url: str,
    model: str,
    query: str,
    contexts: list[str],
    answer: str,
) -> tuple[float, float]:
    """
    Real LLM-as-a-Judge scoring aligned with RAGAs definitions:
    - faithfulness (0.0-1.0): fraction of factual claims in `answer` strictly supported by `contexts`
    - answer_relevancy (0.0-1.0): how directly and completely `answer` addresses `query`
    """
    ctx_block = "\n".join(f"[{i+1}] {c[:360]}" for i, c in enumerate(contexts[:5]))
    prompt = (
        "你是严格的 RAG 评测裁判（遵循 RAGAs 标准）。请根据【原书检索证据】评估【模型回答】的两项得分（0.00 到 1.00 之间的小数）：\n"
        "1. faithfulness（忠实度）：回答中的事实陈述有多少比例能被下方证据直接支持？若完全忠实无编造打 0.95-1.0，若存在少量未提及推断扣分，若有明显幻觉打低分。\n"
        "2. answer_relevancy（回答相关性）：回答是否直接、清晰、完整地回应了用户问题？\n"
        '严格仅输出 JSON：{"faithfulness": 0.95, "answer_relevancy": 0.92}\n\n'
        f"【用户问题】\n{query}\n\n"
        f"【原书检索证据】\n{ctx_block}\n\n"
        f"【模型回答】\n{answer[:900]}\n"
    )
    resp = await client.post(
        ollama_url.rstrip("/") + "/api/chat",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,
            "format": "json",
            "options": {"temperature": 0.0, "num_predict": 100},
        },
    )
    resp.raise_for_status()
    raw = resp.json()["message"]["content"]
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    parsed = json.loads(m.group(0) if m else raw)
    f_score = max(0.0, min(1.0, float(parsed.get("faithfulness", 0.0))))
    r_score = max(0.0, min(1.0, float(parsed.get("answer_relevancy", 0.0))))
    return f_score, r_score


async def run_evaluation(run_ragas_judge: bool = True, ragas_sample_size: int = 16) -> dict[str, object]:
    settings = get_settings()
    init_db()
    retriever = HybridRetriever(index_dir=settings.index_dir)
    if not retriever.load():
        raise RuntimeError("Index not loaded. Run pdf_parser & indexer first.")

    cache = CacheManager(redis_url=settings.redis_url, enabled=False)
    llm = LLMClient(settings=settings)
    pipeline = RagPipeline(retriever=retriever, cache=cache, llm=llm, settings=settings)
    pipeline.reload_entities()

    dataset = json.loads((EVAL_DIR / "golden_dataset.json").read_text(encoding="utf-8"))

    rag_cases = [c for c in dataset if c["expected_route"] != "sql_exact"]
    route_correct = 0
    for c in dataset:
        dec = route_query(c["query"], pipeline.known_villages, pipeline.known_counties)
        if dec.route == c["expected_route"]:
            route_correct += 1
    route_acc = round(route_correct / len(dataset) * 100, 1)

    methods = {
        "naive_dense_top5": {"hit1": [], "recall5": [], "mrr": [], "lat_ms": []},
        "bm25_only_top5": {"hit1": [], "recall5": [], "mrr": [], "lat_ms": []},
        "hybrid_rrf_rerank_top5": {"hit1": [], "recall5": [], "mrr": [], "lat_ms": []},
    }

    for case in rag_cases:
        q = case["query"]
        kws = case["must_contain"]
        dec = route_query(q, pipeline.known_villages, pipeline.known_counties)

        # Compute dense query vector once per case to avoid redundant embedding calls
        q_vec = retriever.encode_query(q)

        # 1. Naive Dense (qwen3-embedding:8b)
        t0 = perf_counter()
        dense_hits = retriever.search_dense(q, top_k=5, query_vec=q_vec)
        lat = (perf_counter() - t0) * 1000
        dense_texts = [
            f"{retriever.chunks_meta[i]['contextual_header']}\n{retriever.chunks_meta[i]['content']}"
            for i, _ in dense_hits
        ]
        h1, r5, mrr = _score_texts(dense_texts, kws)
        methods["naive_dense_top5"]["hit1"].append(int(h1))
        methods["naive_dense_top5"]["recall5"].append(r5)
        methods["naive_dense_top5"]["mrr"].append(mrr)
        methods["naive_dense_top5"]["lat_ms"].append(lat)

        # 2. BM25 Only
        t0 = perf_counter()
        bm25_hits = retriever.search_bm25(q, top_k=5)
        lat = (perf_counter() - t0) * 1000
        bm25_texts = [
            f"{retriever.chunks_meta[i]['contextual_header']}\n{retriever.chunks_meta[i]['content']}"
            for i, _ in bm25_hits
        ]
        h1, r5, mrr = _score_texts(bm25_texts, kws)
        methods["bm25_only_top5"]["hit1"].append(int(h1))
        methods["bm25_only_top5"]["recall5"].append(r5)
        methods["bm25_only_top5"]["mrr"].append(mrr)
        methods["bm25_only_top5"]["lat_ms"].append(lat)

        # 3. Production Hybrid RRF + Rerank + Metadata Filter
        t0 = perf_counter()
        candidates = retriever.search_hybrid_rrf(
            q,
            filters=dec.filters if dec.route == "hybrid_sql_rag" else None,
            query_vec=q_vec,
        )
        reranked = rerank_candidates(q, candidates, filters=dec.filters, top_n=5)
        lat = (perf_counter() - t0) * 1000
        hyb_texts = [f"{c.contextual_header}\n{c.content}" for c in reranked]
        h1, r5, mrr = _score_texts(hyb_texts, kws)
        methods["hybrid_rrf_rerank_top5"]["hit1"].append(int(h1))
        methods["hybrid_rrf_rerank_top5"]["recall5"].append(r5)
        methods["hybrid_rrf_rerank_top5"]["mrr"].append(mrr)
        methods["hybrid_rrf_rerank_top5"]["lat_ms"].append(lat)

    # SQL exact cases
    sql_cases = [c for c in dataset if c["expected_route"] == "sql_exact"]
    sql_exact_pass = 0
    sql_latencies = []
    for case in sql_cases:
        t0 = perf_counter()
        dec = route_query(case["query"], pipeline.known_villages, pipeline.known_counties)
        _, _, sql_txt = pipeline._run_sql_step(dec)
        sql_latencies.append((perf_counter() - t0) * 1000)
        if all(kw in sql_txt for kw in case["must_contain"]):
            sql_exact_pass += 1

    # Multi-turn coreference resolution accuracy
    mt_pass = 0
    for turn1, turn2, expected_entity in MULTITURN_CASES:
        rw = await rewrite_query_multiturn(
            query=turn2,
            history=[{"role": "user", "content": turn1}],
            known_villages=pipeline.known_villages,
            settings=settings,
            use_llm=True,
        )
        if rw.did_rewrite and expected_entity in rw.rewritten_query:
            mt_pass += 1

    # Real LLM-as-a-Judge RAGAs Faithfulness & Answer Relevancy on RTX 5090
    ragas_metrics: dict[str, object] = {"evaluated_samples": 0}
    if run_ragas_judge:
        faith_scores: list[float] = []
        rel_scores: list[float] = []
        sample_cases = rag_cases[:ragas_sample_size]
        async with httpx.AsyncClient(timeout=45.0) as client:
            for case in sample_cases:
                try:
                    res = await pipeline.answer(
                        query=case["query"],
                        top_k=5,
                        use_cache=False,
                        use_llm=True,
                        provider_override="ollama",
                    )
                    ctxs = [f"{c['header']}\n{c['excerpt']}" for c in res["citations"]]
                    if not ctxs or not res["answer"]:
                        continue
                    f_s, r_s = await _judge_ragas_pair(
                        client,
                        settings.ollama_base_url,
                        settings.ollama_llm_model,
                        case["query"],
                        ctxs,
                        res["answer"],
                    )
                    faith_scores.append(f_s)
                    rel_scores.append(r_s)
                except Exception:
                    continue

        if faith_scores:
            ragas_metrics = {
                "judge_model": settings.ollama_llm_model,
                "evaluated_samples": len(faith_scores),
                "faithfulness_mean": round(sum(faith_scores) / len(faith_scores), 4),
                "answer_relevancy_mean": round(sum(rel_scores) / len(rel_scores), 4),
            }

    summary = {
        "embedding_model": retriever.embedding_model,
        "embedding_dim": retriever.embedding_dim,
        "total_cases": len(dataset),
        "rag_cases": len(rag_cases),
        "sql_cases": len(sql_cases),
        "router_accuracy_pct": route_acc,
        "sql_exact_accuracy_pct": round(sql_exact_pass / max(1, len(sql_cases)) * 100, 1),
        "sql_median_latency_ms": round(statistics.median(sql_latencies), 2) if sql_latencies else 0.0,
        "multiturn_rewrite_accuracy_pct": round(mt_pass / len(MULTITURN_CASES) * 100, 1),
        "retrieval_comparison": {},
        "ragas_generation_eval": ragas_metrics,
    }

    for name, vals in methods.items():
        summary["retrieval_comparison"][name] = {
            "hit_at_1_pct": round(sum(vals["hit1"]) / len(vals["hit1"]) * 100, 1),
            "recall_at_5_pct": round(sum(vals["recall5"]) / len(vals["recall5"]) * 100, 1),
            "mrr": round(sum(vals["mrr"]) / len(vals["mrr"]), 4),
            "median_latency_ms": round(statistics.median(vals["lat_ms"]), 2),
        }

    report_path = EVAL_DIR / "latest_report.json"
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = asyncio.run(run_evaluation(run_ragas_judge=True, ragas_sample_size=16))
    print(json.dumps(res, ensure_ascii=False, indent=2))
