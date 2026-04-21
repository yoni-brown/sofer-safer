"""Hybrid retrieval: fuse semantic and BM25 rankings via Reciprocal Rank Fusion.

RRF is the standard, parameter-free way to blend heterogeneous rankers:
    score(d) = sum over rankers r of 1 / (k_rrf + rank_r(d))
with k_rrf=60 a robust default. It naturally handles scale mismatches between
cosine similarities (0..1) and BM25 scores (unbounded, negative in SQLite).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from store import Store
from bm25 import search as bm25_search


K_RRF = 60


def _rrf_score(rank: int) -> float:
    return 1.0 / (K_RRF + rank)


def hybrid_retrieve(
    store: Store,
    query_vec: np.ndarray,
    query_text: str,
    *,
    k: int = 50,
    per_ranker_k: int | None = None,
) -> list[tuple[float, int, dict]]:
    """Return top-k (score, seg_id, signals) after fusing semantic and BM25.

    signals contains per-ranker ranks and raw scores so the caller can debug
    or weight them differently downstream.
    """
    per = per_ranker_k or (k * 4)

    sem_hits = store.search(query_vec, k=per)
    try:
        bm_hits = bm25_search(query_text, k=per)
    except Exception as e:
        print(f"[hybrid] bm25 unavailable ({e}); using semantic only", flush=True)
        bm_hits = []

    fused: dict[int, dict] = {}
    for rank, (score, seg_id) in enumerate(sem_hits):
        fused.setdefault(seg_id, {"sem_rank": None, "sem_score": None, "bm_rank": None, "bm_score": None})
        fused[seg_id]["sem_rank"] = rank
        fused[seg_id]["sem_score"] = score
    for rank, (score, seg_id) in enumerate(bm_hits):
        fused.setdefault(seg_id, {"sem_rank": None, "sem_score": None, "bm_rank": None, "bm_score": None})
        fused[seg_id]["bm_rank"] = rank
        fused[seg_id]["bm_score"] = score

    scored = []
    for seg_id, sigs in fused.items():
        s = 0.0
        if sigs["sem_rank"] is not None:
            s += _rrf_score(sigs["sem_rank"])
        if sigs["bm_rank"] is not None:
            s += _rrf_score(sigs["bm_rank"])
        scored.append((s, seg_id, sigs))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:k]
