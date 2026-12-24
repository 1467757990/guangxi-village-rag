"""
Builds and persists the Hybrid Retrieval Index:
1. Pre-built BM25 inverted index (`bm25_index.json`) with Guangxi architecture domain terms
2. Normalized Dense Vector matrix (`embeddings.npy` + `vector_meta.json`) via either:
   - RTX 5090 / Ollama (`qwen3-embedding:8b`) for genuine 8B semantic embeddings, OR
   - Fast deterministic hashed-projection dense vectors (`local_svd`) for zero-GPU CI/demo runs
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import httpx
import numpy as np

from app.config import get_settings
from app.db.models import PassageChunk, Village
from app.db.session import get_session, init_db
from app.rag.tokenizer import tokenize_zh

LOCAL_DENSE_DIM = 384


def _hash_embed_texts(texts: list[str], dim: int = LOCAL_DENSE_DIM) -> np.ndarray:
    """Fast deterministic char-ngram dense embedding (L2-normalized) for zero-GPU mode."""
    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, txt in enumerate(texts):
        toks = tokenize_zh(txt)
        if not toks:
            continue
        tf = Counter(toks)
        for tok, cnt in tf.items():
            h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(h[:4], "little") % dim
            sign = 1.0 if (h[4] & 1) == 0 else -1.0
            mat[row_idx, bucket] += sign * (1.0 + math.log(cnt))
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (mat / norms).astype(np.float32)


_EMBED_HTTP_CLIENT = httpx.Client(
    timeout=httpx.Timeout(connect=5.0, read=120.0, write=15.0, pool=10.0),
    limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
)


def _ollama_embed_texts(
    texts: list[str],
    base_url: str,
    model: str,
    batch_size: int = 32,
    dim_cap: int = 512,
) -> np.ndarray:
    """Calls Ollama `/api/embed` in batches via a pooled HTTP client and L2-normalizes vectors."""
    url = base_url.rstrip("/") + "/api/embed"
    all_vecs: list[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = _EMBED_HTTP_CLIENT.post(url, json={"model": model, "input": batch, "keep_alive": "30m"})
        resp.raise_for_status()
        data = resp.json()
        embs = np.array(data["embeddings"], dtype=np.float32)
        if embs.shape[1] > dim_cap:
            # Matryoshka truncation to compact 512 dims for fast RAM search
            embs = embs[:, :dim_cap]
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        all_vecs.append((embs / norms).astype(np.float32))
    return np.vstack(all_vecs) if all_vecs else np.zeros((0, dim_cap), dtype=np.float32)


def embed_query(query: str, backend: str, dim: int, ollama_url: str, ollama_model: str) -> np.ndarray:
    if backend == "ollama":
        try:
            vec = _ollama_embed_texts([query], ollama_url, ollama_model, batch_size=1, dim_cap=dim)
            return vec[0]
        except Exception:
            # Graceful fallback if Ollama tunnel temporarily down
            return _hash_embed_texts([query], dim=dim)[0]
    return _hash_embed_texts([query], dim=dim)[0]


def build_hybrid_index(prefer_ollama: bool = False) -> dict[str, object]:
    """Reads all chunks from SQL DB and writes pre-built BM25 inverted index + dense embeddings."""
    settings = get_settings()
    init_db()
    settings.index_dir.mkdir(parents=True, exist_ok=True)

    with get_session() as db:
        villages = db.query(Village).all()
        chunks = db.query(PassageChunk).order_by(PassageChunk.id.asc()).all()

    village_names = {v.name for v in villages if len(v.name) >= 2}
    n_docs = len(chunks)
    if n_docs == 0:
        raise RuntimeError("No chunks found in database. Run pdf_parser or sample_seed first.")

    # 1. Build BM25 Inverted Index
    postings: dict[str, list[list[int]]] = defaultdict(list)
    doc_lens: list[int] = []
    chunk_meta: list[dict[str, object]] = []
    embed_inputs: list[str] = []

    for doc_idx, ch in enumerate(chunks):
        full_text = f"{ch.contextual_header}\n{ch.content}"
        embed_inputs.append(full_text[:900])
        toks = tokenize_zh(full_text, extra_terms=village_names)
        doc_lens.append(len(toks))
        tf = Counter(toks)
        for tok, freq in tf.items():
            postings[tok].append([doc_idx, freq])

        chunk_meta.append(
            {
                "id": ch.id,
                "chunk_uid": ch.chunk_uid,
                "volume": ch.volume,
                "corridor": ch.corridor,
                "village_name": ch.village_name,
                "city": ch.city,
                "page": ch.page,
                "contextual_header": ch.contextual_header,
                "content": ch.content,
            }
        )

    avg_dl = sum(doc_lens) / max(1, n_docs)

    bm25_payload = {
        "n_docs": n_docs,
        "avg_dl": avg_dl,
        "doc_lens": doc_lens,
        "village_names": sorted(village_names),
        "postings": dict(postings),
    }
    (settings.index_dir / "bm25_index.json").write_text(
        json.dumps(bm25_payload, ensure_ascii=False), encoding="utf-8"
    )
    (settings.index_dir / "chunks_meta.json").write_text(
        json.dumps(chunk_meta, ensure_ascii=False), encoding="utf-8"
    )

    # 2. Build Dense Embeddings (try Ollama if preferred, else local_svd)
    used_backend = "local_svd"
    if prefer_ollama or settings.embedding_backend == "ollama":
        try:
            vectors = _ollama_embed_texts(
                embed_inputs,
                base_url=settings.ollama_base_url,
                model=settings.ollama_embedding_model,
                batch_size=32,
                dim_cap=512,
            )
            used_backend = "ollama"
        except Exception as exc:
            print(f"⚠️ Ollama embedding unavailable ({exc}), falling back to local_svd dense index.")
            vectors = _hash_embed_texts(embed_inputs, dim=LOCAL_DENSE_DIM)
            used_backend = "local_svd"
    else:
        vectors = _hash_embed_texts(embed_inputs, dim=LOCAL_DENSE_DIM)

    np.save(settings.index_dir / "embeddings.npy", vectors)
    vector_meta = {
        "backend": used_backend,
        "model": settings.ollama_embedding_model if used_backend == "ollama" else "hash-ngram-384",
        "n_docs": int(vectors.shape[0]),
        "dim": int(vectors.shape[1]),
    }
    (settings.index_dir / "vector_meta.json").write_text(
        json.dumps(vector_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return {
        "n_docs": n_docs,
        "vocab_size": len(postings),
        "embedding_backend": used_backend,
        "embedding_dim": int(vectors.shape[1]),
    }


if __name__ == "__main__":
    res = build_hybrid_index()
    print("✅ Built Hybrid Index:", res)
