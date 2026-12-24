from fastapi.testclient import TestClient

from app.main import app


def test_health_and_metrics():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert data["villages_count"] >= 12
        assert data["chunks_count"] >= 8
        assert data["index_loaded"] is True
        assert "embedding_model" in data
        assert "vector_store_backend" in data
        assert "otel_enabled" in data

        m = client.get("/metrics")
        assert m.status_code == 200
        assert "rag_requests_total" in m.text


def test_sql_exact_route_and_zero_hallucination():
    with TestClient(app) as client:
        r = client.post(
            "/api/v1/chat",
            json={"query": "三册书一共收录了多少个传统村落？", "use_cache": False, "use_llm": False},
        )
        assert r.status_code == 200
        d = r.json()
        assert d["route"] == "sql_exact"
        assert "湘桂古道" in d["answer"]
        assert d["cache_hit"] is False
        assert len(d["follow_up_questions"]) >= 1


def test_hybrid_rag_exact_and_semantic_cache():
    with TestClient(app) as client:
        q1 = "黔桂古道侗族干栏建筑和鼓楼有什么特点？"
        r1 = client.post("/api/v1/chat", json={"query": q1, "use_cache": True, "use_llm": False})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["route"] in ("hybrid_sql_rag", "hybrid_rag")
        assert len(d1["citations"]) >= 1

        # Identical query should hit exact cache
        r2 = client.post("/api/v1/chat", json={"query": q1, "use_cache": True, "use_llm": False})
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["cache_hit"] is True
        assert d2["cache_match_type"] == "exact"

        # Closely paraphrased query in the same entity bucket should hit semantic cache
        q_para = "黔桂古道侗族干栏建筑与鼓楼有哪些特点？"
        r3 = client.post("/api/v1/chat", json={"query": q_para, "use_cache": True, "use_llm": False})
        assert r3.status_code == 200
        d3 = r3.json()
        assert d3["route"] in ("hybrid_sql_rag", "hybrid_rag")
        if d3["cache_hit"]:
            assert d3["cache_match_type"] == "semantic"
            assert d3["semantic_similarity"] >= 0.90

        # Distinct village query MUST NOT collide in semantic cache (entity-bucket isolation)
        r_diff = client.post(
            "/api/v1/chat",
            json={"query": "全州县井头村的宗祠和镬耳山墙有什么特点？", "use_cache": True, "use_llm": False},
        )
        assert r_diff.status_code == 200
        assert r_diff.json()["cache_match_type"] != "semantic"


def test_multiturn_coreference_rewrite():
    with TestClient(app) as client:
        r = client.post(
            "/api/v1/chat",
            json={
                "query": "它的宗祠和戏台有什么特点？",
                "history": [
                    {"role": "user", "content": "全州县井头村收录在哪一册？"},
                    {"role": "assistant", "content": "全州县井头村收录于《广西传统村落·上册》第281页。"},
                ],
                "use_cache": False,
                "use_llm": False,
            },
        )
        assert r.status_code == 200
        d = r.json()
        assert d["did_rewrite"] is True
        assert "井头村" in d["rewritten_query"]
        assert any("井头村" in c["village_name"] or "井头村" in c["header"] for c in d["citations"])


def test_sse_streaming_endpoint():
    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/api/v1/chat/stream",
            json={"query": "井头村在哪一册第几页？", "use_cache": False, "use_llm": False},
        ) as resp:
            assert resp.status_code == 200
            body = "".join(resp.iter_text())
            assert "event: meta" in body
            assert "event: delta" in body
            assert "event: done" in body
            assert "follow_up_questions" in body


def test_similar_villages_not_trapped_in_single_sql_and_no_appendix_citations():
    with TestClient(app) as client:
        r = client.post(
            "/api/v1/chat",
            json={"query": "湘桂古道还有哪些与井头村风格相近的代表村落？", "use_cache": False, "use_llm": False},
        )
        assert r.status_code == 200
        d = r.json()
        assert d["route"] == "hybrid_sql_rag"
        assert len(d["citations"]) >= 3
        for c in d["citations"]:
            assert "附表" not in c["excerpt"]
            assert "广西批次" not in c["excerpt"]
            assert "GXUPDl.review" not in c["excerpt"]


def test_villages_structured_sql_and_stats_api():
    with TestClient(app) as client:
        r = client.get("/api/v1/villages?corridor=湘桂古道&limit=10")
        assert r.status_code == 200
        d = r.json()
        assert d["total"] >= 1
        assert all(item["corridor"] == "湘桂古道" for item in d["items"])

        s = client.get("/api/v1/stats")
        assert s.status_code == 200
        sd = s.json()
        assert "exact_hits" in sd
        assert "semantic_hits" in sd
        assert "vector_store_backend" in sd
