import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Optional

import faiss
import httpx
import numpy as np
from flashrank import Ranker, RerankRequest

from .config import (
    CHUNKS_META_PATH,
    DATA_DIR,
    EMBED_MODEL,
    EMBED_NUM_CTX,
    FAISS_INDEX_PATH,
    FAISS_TOP_K,
    NOMIC_DOCUMENT_PREFIX,
    NOMIC_QUERY_PREFIX,
    OLLAMA_BASE_URL,
    POLICIES_DIR,
    POLICY_VERSION,
    RERANK_TOP_N,
    RERANKER_MODEL,
)

_index: Optional[faiss.Index] = None
_chunks: list[dict[str, Any]] = []
_ranker: Optional[Ranker] = None


def _get_ranker() -> Ranker:
    global _ranker
    if _ranker is None:
        cache_dir = DATA_DIR / "flashrank_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        _ranker = Ranker(model_name=RERANKER_MODEL, cache_dir=str(cache_dir))
    return _ranker


def _parse_roles(applies_to_raw: str) -> list[str]:
    text = applies_to_raw.lower()
    if "all employees" in text or (
        "full-time" in text and "contract" in text and "intern" in text
    ):
        return ["full-time", "contract", "intern"]
    roles: list[str] = []
    if "all full-time and contract" in text:
        roles.extend(["full-time", "contract"])
    else:
        for role_name in ("full-time", "contract", "intern", "manager", "executive", "finance"):
            if role_name in text:
                roles.append(role_name)
    return roles or ["full-time", "contract"]


def load_and_chunk_policies() -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for path in sorted(POLICIES_DIR.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        policy_id_match = re.search(r"Policy ID:\s*([A-Z0-9\-]+)", raw)
        version_match = re.search(r"Version:\s*([0-9\.]+)", raw)
        applies_match = re.search(r"Applies To:\s*(.+)", raw)
        policy_id = policy_id_match.group(1) if policy_id_match else path.stem
        version = version_match.group(1) if version_match else POLICY_VERSION
        applies_to = applies_match.group(1).strip() if applies_match else "All full-time and contract employees"
        roles = _parse_roles(applies_to)

        # Split by ## Section headings
        parts = re.split(r"(?=^##\s+)", raw, flags=re.MULTILINE)
        for idx, part in enumerate(parts):
            text = part.strip()
            if not text or not text.startswith("## "):
                continue
            first_line = text.splitlines()[0].lstrip("# ").strip()
            sec_ver_match = re.search(r"Version:\s*([0-9\.]+)", text)
            sec_applies_match = re.search(r"Applies To:\s*(.+)", text)
            sec_version = sec_ver_match.group(1) if sec_ver_match else version
            sec_applies = sec_applies_match.group(1).strip() if sec_applies_match else applies_to
            sec_roles = _parse_roles(sec_applies)
            chunk_id = f"{policy_id}#sec-{idx}"
            chunks.append(
                {
                    "id": chunk_id,
                    "policy_id": policy_id,
                    "version": sec_version,
                    "applies_to": sec_applies,
                    "roles": sec_roles,
                    "section": first_line,
                    "source": path.name,
                    "text": f"[{policy_id} | {first_line}]\n{text}",
                }
            )
    return chunks


def embed_texts(texts: list[str]) -> np.ndarray:
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(
            f"{OLLAMA_BASE_URL}/api/embed",
            json={
                "model": EMBED_MODEL,
                "input": texts,
                "options": {"num_ctx": EMBED_NUM_CTX},
            },
        )
        if resp.status_code == 404:
            # Fallback for older Ollama versions
            embeddings = []
            for t in texts:
                r = client.post(
                    f"{OLLAMA_BASE_URL}/api/embeddings",
                    json={
                        "model": EMBED_MODEL,
                        "prompt": t,
                        "options": {"num_ctx": EMBED_NUM_CTX},
                    },
                )
                r.raise_for_status()
                embeddings.append(r.json()["embedding"])
            arr = np.array(embeddings, dtype=np.float32)
        else:
            resp.raise_for_status()
            arr = np.array(resp.json()["embeddings"], dtype=np.float32)

    # L2 normalize for cosine similarity with IndexFlatIP
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return arr / norms


def embed_query(query: str) -> np.ndarray:
    """Embed a user query with the Nomic search_query prefix."""
    return embed_texts([f"{NOMIC_QUERY_PREFIX}{query}"])


def _compute_corpus_hash() -> str:
    h = hashlib.sha256()
    h.update(f"{POLICY_VERSION}|{EMBED_MODEL}|{NOMIC_DOCUMENT_PREFIX}|role_version_v3".encode("utf-8"))
    for path in sorted(POLICIES_DIR.glob("*.md")):
        h.update(path.name.encode("utf-8"))
        h.update(path.read_bytes())
    return h.hexdigest()


def build_or_load_index(force_rebuild: bool = False) -> None:
    global _index, _chunks
    corpus_hash = _compute_corpus_hash()
    if (
        not force_rebuild
        and FAISS_INDEX_PATH.exists()
        and CHUNKS_META_PATH.exists()
    ):
        meta = json.loads(CHUNKS_META_PATH.read_text(encoding="utf-8"))
        if (
            meta.get("policy_version") == POLICY_VERSION
            and meta.get("embed_model") == EMBED_MODEL
            and meta.get("corpus_hash") == corpus_hash
            and meta.get("nomic_prefixes") is True
        ):
            _chunks = meta["chunks"]
            _index = faiss.read_index(str(FAISS_INDEX_PATH))
            _get_ranker()
            return

    _chunks = load_and_chunk_policies()
    if not _chunks:
        raise RuntimeError(f"No policy chunks found in {POLICIES_DIR}")

    vectors = embed_texts([f"{NOMIC_DOCUMENT_PREFIX}{c['text']}" for c in _chunks])
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    _index = index

    faiss.write_index(_index, str(FAISS_INDEX_PATH))
    CHUNKS_META_PATH.write_text(
        json.dumps(
            {
                "policy_version": POLICY_VERSION,
                "embed_model": EMBED_MODEL,
                "corpus_hash": corpus_hash,
                "nomic_prefixes": True,
                "chunks": _chunks,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _get_ranker()


def _chunk_matches_filter(
    chunk: dict[str, Any],
    role: Optional[str],
    active_version: Optional[str],
) -> bool:
    if active_version is not None and str(chunk.get("version", "")) != str(active_version):
        return False
    chunk_roles = [str(r).strip().lower() for r in chunk.get("roles", [])]
    if role is None:
        # No role selected: only general clauses, never role-restricted ones like intern-only
        return "all" in chunk_roles or "full-time" in chunk_roles or "contract" in chunk_roles
    return "all" in chunk_roles or role.strip().lower() in chunk_roles


def retrieve_and_rerank(
    query: str,
    top_k: int = FAISS_TOP_K,
    top_n: int = RERANK_TOP_N,
    role: Optional[str] = None,
    active_version: Optional[str] = POLICY_VERSION,
    use_reranker: bool = True,
) -> dict[str, Any]:
    global _index, _chunks
    if _index is None or not _chunks:
        build_or_load_index()

    # 0. Pre-filter allowed chunk indices by role and active policy version BEFORE FAISS search
    allowed_indices = [
        i for i, c in enumerate(_chunks) if _chunk_matches_filter(c, role, active_version)
    ]

    # 1. Embed query
    t0 = time.perf_counter()
    q_vec = embed_query(query)
    embedding_ms = (time.perf_counter() - t0) * 1000.0

    if not allowed_indices:
        return {
            "chunks": [],
            "query_embedding": q_vec[0].tolist(),
            "embedding_ms": round(embedding_ms, 2),
            "retrieval_ms": 0.0,
            "reranking_ms": 0.0,
            "max_rerank_score": 0.0,
            "max_faiss_score": 0.0,
            "filtered_candidates": 0,
        }

    # 2. FAISS semantic retrieval restricted to allowed_indices
    t1 = time.perf_counter()
    k = min(top_k, len(allowed_indices))
    sel = faiss.IDSelectorBatch(np.array(allowed_indices, dtype=np.int64))
    params = faiss.SearchParameters(sel=sel)
    scores, indices = _index.search(q_vec, k, params=params)
    retrieval_ms = (time.perf_counter() - t1) * 1000.0

    candidates = []
    passages = []
    faiss_scores_by_id: dict[str, float] = {}
    for rank_idx, chunk_idx in enumerate(indices[0]):
        if chunk_idx < 0 or chunk_idx >= len(_chunks):
            continue
        chunk = _chunks[chunk_idx]
        f_score = float(scores[0][rank_idx])
        candidates.append((chunk, f_score))
        faiss_scores_by_id[chunk["id"]] = f_score
        passages.append({"id": chunk["id"], "text": chunk["text"], "meta": chunk})

    if not passages:
        return {
            "chunks": [],
            "query_embedding": q_vec[0].tolist(),
            "embedding_ms": round(embedding_ms, 2),
            "retrieval_ms": round(retrieval_ms, 2),
            "reranking_ms": 0.0,
            "max_rerank_score": 0.0,
            "max_faiss_score": 0.0,
            "filtered_candidates": len(allowed_indices),
        }

    # 3. Optional FlashRank reranking
    if use_reranker:
        t2 = time.perf_counter()
        ranker = _get_ranker()
        rerank_req = RerankRequest(query=query, passages=passages)
        reranked = ranker.rerank(rerank_req)
        reranking_ms = (time.perf_counter() - t2) * 1000.0

        results = []
        for item in reranked[:top_n]:
            meta = item["meta"]
            results.append(
                {
                    "id": meta["id"],
                    "policy_id": meta["policy_id"],
                    "version": meta.get("version"),
                    "section": meta["section"],
                    "source": meta["source"],
                    "text": meta["text"],
                    "faiss_score": round(faiss_scores_by_id.get(meta["id"], 0.0), 4),
                    "rerank_score": round(float(item["score"]), 4),
                }
            )
    else:
        reranking_ms = 0.0
        results = []
        for chunk, f_score in candidates[:top_n]:
            results.append(
                {
                    "id": chunk["id"],
                    "policy_id": chunk["policy_id"],
                    "version": chunk.get("version"),
                    "section": chunk["section"],
                    "source": chunk["source"],
                    "text": chunk["text"],
                    "faiss_score": round(f_score, 4),
                    "rerank_score": round(f_score, 4),
                }
            )

    max_rerank = max((r["rerank_score"] for r in results), default=0.0)
    max_faiss = max(faiss_scores_by_id.values(), default=0.0)

    return {
        "chunks": results,
        "query_embedding": q_vec[0].tolist(),
        "embedding_ms": round(embedding_ms, 2),
        "retrieval_ms": round(retrieval_ms, 2),
        "reranking_ms": round(reranking_ms, 2),
        "max_rerank_score": round(max_rerank, 4),
        "max_faiss_score": round(max_faiss, 4),
        "filtered_candidates": len(allowed_indices),
    }
