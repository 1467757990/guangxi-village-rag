"""
High-speed Hybrid Retriever combining:
1. Pre-built Domain BM25 inverted index (O(posting_len), ~2ms across 3,557 chunks)
2. Pluggable Dense Vector Store (Milvus HNSW OR Exact BLAS NumPy over RTX 5090 qwen3-embedding:8b)
3. Reciprocal Rank Fusion (RRF) with metadata pre-filtering
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from app.config import get_settings
from app.ingestion.indexer import embed_query
from app.observability.metrics import RETRIEVAL_LATENCY
from app.rag.sql_engine import ExtractedFilters
from app.rag.tokenizer import tokenize_zh
from app.rag.vector_store import BaseVectorStore, create_vector_store


@dataclass
class RetrievedChunk:
    doc_idx: int
    chunk_uid: str
    volume: str
    corridor: str
    village_name: str
    city: str
    page: int
    contextual_header: str
    content: str
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0


class HybridRetriever:
    def __init__(self, index_dir: Path | None = None):
        settings = get_settings()
        self.settings = settings
        self.index_dir = index_dir or settings.index_dir
        self.loaded = False

        self.n_docs = 0
        self.avg_dl = 1.0
        self.doc_lens: list[int] = []
        self.postings: dict[str, list[list[int]]] = {}
        self.village_names: set[str] = set()
        self.chunks_meta: list[dict[str, Any]] = []
        self.vector_store: BaseVectorStore | None = None
        self.embedding_backend = "local_svd"
        self.embedding_dim = 384
        self.embedding_model = "hash-ngram-384"
        self.vector_store_backend = "numpy_blas"

    def load(self) -> bool:
        bm25_file = self.index_dir / "bm25_index.json"
        meta_file = self.index_dir / "chunks_meta.json"
        emb_file = self.index_dir / "embeddings.npy"
        vec_meta_file = self.index_dir / "vector_meta.json"

        if not (bm25_file.exists() and meta_file.exists() and emb_file.exists()):
            self.loaded = False
            return False

        bm25_data = json.loads(bm25_file.read_text(encoding="utf-8"))
        self.n_docs = int(bm25_data["n_docs"])
        self.avg_dl = float(bm25_data["avg_dl"])
        self.doc_lens = bm25_data["doc_lens"]
        self.postings = bm25_data["postings"]
        self.village_names = set(bm25_data.get("village_names", []))

        self.chunks_meta = json.loads(meta_file.read_text(encoding="utf-8"))
        embeddings = np.load(emb_file).astype(np.float32)

        if vec_meta_file.exists():
            vm = json.loads(vec_meta_file.read_text(encoding="utf-8"))
            self.embedding_backend = vm.get("backend", "local_svd")
            self.embedding_dim = int(vm.get("dim", embeddings.shape[1]))
            self.embedding_model = vm.get("model", "hash-ngram-384")
        else:
            self.embedding_dim = int(embeddings.shape[1])

        self.vector_store = create_vector_store(
            embeddings=embeddings,
            chunks_meta=self.chunks_meta,
            milvus_uri=self.settings.milvus_uri,
            milvus_collection=self.settings.milvus_collection,
        )
        self.vector_store_backend = self.vector_store.backend_name
        self.loaded = True
        return True

    def encode_query(self, query: str) -> np.ndarray:
        return embed_query(
            query=query,
            backend=self.embedding_backend,
            dim=self.embedding_dim,
            ollama_url=self.settings.ollama_base_url,
            ollama_model=self.settings.ollama_embedding_model,
        )

    def _matches_hard_filter(self, meta: dict[str, Any], filters: ExtractedFilters | None) -> bool:
        if not filters:
            return True
        if filters.volume and meta.get("volume") != filters.volume:
            return False
        if filters.corridor and meta.get("corridor") != filters.corridor:
            return False
        return True

    def search_bm25(
        self,
        query: str,
        top_k: int = 15,
        filters: ExtractedFilters | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> list[tuple[int, float]]:
        t0 = perf_counter()
        if not self.loaded:
            return []

        q_tokens = tokenize_zh(query, extra_terms=self.village_names)
        scores: dict[int, float] = {}
        n = self.n_docs

        for tok in set(q_tokens):
            plist = self.postings.get(tok)
            if not plist:
                continue
            df = len(plist)
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            boost = 1.6 if len(tok) >= 3 or tok in self.village_names else 1.0
            for doc_idx, tf in plist:
                dl = self.doc_lens[doc_idx]
                denom = tf + k1 * (1.0 - b + b * dl / self.avg_dl)
                scores[doc_idx] = scores.get(doc_idx, 0.0) + boost * idf * (tf * (k1 + 1.0)) / denom

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        if filters and (filters.corridor or filters.volume):
            filtered = [pair for pair in ranked if self._matches_hard_filter(self.chunks_meta[pair[0]], filters)]
            if len(filtered) >= 3:
                ranked = filtered

        RETRIEVAL_LATENCY.labels(stage="bm25").observe(perf_counter() - t0)
        return ranked[:top_k]

    def search_dense(
        self,
        query: str,
        top_k: int = 15,
        filters: ExtractedFilters | None = None,
        query_vec: np.ndarray | None = None,
    ) -> list[tuple[int, float]]:
        t0 = perf_counter()
        if not self.loaded or self.vector_store is None or self.n_docs == 0:
            return []

        vec = query_vec if query_vec is not None else self.encode_query(query)
        hits = self.vector_store.search(
            query_vec=vec,
            top_k=top_k,
            corridor=filters.corridor if filters else None,
            volume=filters.volume if filters else None,
        )
        RETRIEVAL_LATENCY.labels(stage="dense").observe(perf_counter() - t0)
        return hits

    def search_hybrid_rrf(
        self,
        query: str,
        filters: ExtractedFilters | None = None,
        top_k_bm25: int | None = None,
        top_k_dense: int | None = None,
        rrf_k: int | None = None,
        return_limit: int = 15,
        query_vec: np.ndarray | None = None,
    ) -> list[RetrievedChunk]:
        t0 = perf_counter()
        k_bm25 = top_k_bm25 or self.settings.top_k_bm25
        k_dense = top_k_dense or self.settings.top_k_dense
        k_const = rrf_k or self.settings.rrf_k

        bm25_hits = self.search_bm25(query, top_k=k_bm25, filters=filters)
        dense_hits = self.search_dense(query, top_k=k_dense, filters=filters, query_vec=query_vec)

        bm25_map = {idx: score for idx, score in bm25_hits}
        dense_map = {idx: score for idx, score in dense_hits}
        rrf_scores: dict[int, float] = {}

        bm25_weight = 1.4 if self.embedding_backend == "local_svd" else 1.05
        dense_weight = 0.8 if self.embedding_backend == "local_svd" else 1.15

        for rank, (doc_idx, _) in enumerate(bm25_hits, start=1):
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + bm25_weight / (k_const + rank)
        for rank, (doc_idx, _) in enumerate(dense_hits, start=1):
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + dense_weight / (k_const + rank)

        ordered = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:return_limit]
        results: list[RetrievedChunk] = []
        for doc_idx, rrf in ordered:
            m = self.chunks_meta[doc_idx]
            results.append(
                RetrievedChunk(
                    doc_idx=doc_idx,
                    chunk_uid=m["chunk_uid"],
                    volume=m["volume"],
                    corridor=m["corridor"],
                    village_name=m["village_name"],
                    city=m["city"],
                    page=int(m["page"]),
                    contextual_header=m["contextual_header"],
                    content=m["content"],
                    bm25_score=round(bm25_map.get(doc_idx, 0.0), 4),
                    dense_score=round(dense_map.get(doc_idx, 0.0), 4),
                    rrf_score=round(rrf, 6),
                )
            )

        RETRIEVAL_LATENCY.labels(stage="rrf").observe(perf_counter() - t0)
        return results
