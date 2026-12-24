"""
Production Locust load-testing script for Guangxi Village Hybrid RAG.
Run with:
    locust -f benchmark/locustfile.py --host http://127.0.0.1:8000 --headless -u 50 -r 10 -t 30s
"""

import random
from locust import HttpUser, between, task

HOT_QUERIES = [
    "三册书一共收录了多少个传统村落？",
    "桂林市全州县有哪些传统村落？",
    "井头村在哪一册第几页？",
    "黔桂古道侗族干栏建筑和鼓楼有什么特点？",
    "潇贺古道湘赣式民居的天井布局特征是什么？",
    "北海涠洲岛盛塘村的选址和防台风砌筑有什么特色？",
    "西江黄金水道清末民居的三间两廊有什么特点？",
    "南宁市扬美村的魁星楼和门楼有哪些特征？",
]


class RagLoadUser(HttpUser):
    wait_time = between(0.05, 0.2)

    @task(5)
    def ask_cached_hybrid(self):
        q = random.choice(HOT_QUERIES)
        self.client.post(
            "/api/v1/chat",
            json={"query": q, "top_k": 5, "use_cache": True, "use_llm": False},
            name="/api/v1/chat [cached]",
        )

    @task(2)
    def query_structured_villages(self):
        corridor = random.choice(["湘桂古道", "潇贺古道", "黔桂古道", "海上丝绸之路"])
        self.client.get(
            f"/api/v1/villages?corridor={corridor}&limit=20",
            name="/api/v1/villages",
        )
