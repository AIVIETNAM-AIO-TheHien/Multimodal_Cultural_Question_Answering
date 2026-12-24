"""Offline CPU dense vector search, retrieval metrics, and RRF utilities."""

from __future__ import annotations

from collections.abc import Sequence, Set as AbstractSet

import faiss
import numpy as np

__all__ = ["RRF_K", "search", "evaluate", "fuse"]

RRF_K = 60


def _validate_k(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive int")
    return k


def _as_sequence(items: object, name: str) -> list[object]:
    if isinstance(items, np.ndarray):
        if items.ndim != 1:
            raise ValueError(f"{name} must be 1D")
        return items.tolist()
    if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
        raise ValueError(f"{name} must be an ordered sequence")
    return list(items)


def _validate_unique_ids(ids: object, name: str, *, allow_empty: bool = False) -> list[str]:
    raw = _as_sequence(ids, name)
    if not allow_empty and not raw:
        raise ValueError(f"{name} must be non-empty")
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name} must contain non-empty strings")
        doc_id = str(item)
        if doc_id in seen:
            raise ValueError(f"{name} contains duplicate ID: {doc_id!r}")
        seen.add(doc_id)
        cleaned.append(doc_id)
    return cleaned


def _reject_bool_values(value: object, name: str) -> None:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must contain real numeric values")
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_:
            raise ValueError(f"{name} must contain real numeric values")
        return
    if isinstance(value, memoryview):
        if value.format.endswith("?"):
            raise ValueError(f"{name} must contain real numeric values")
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for item in value:
            _reject_bool_values(item, name)


def _normalize_2d(vectors: object, name: str) -> np.ndarray:
    if not isinstance(vectors, np.ndarray):
        _reject_bool_values(vectors, name)
    arr = np.asarray(vectors)
    is_real = np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
    if arr.dtype == np.bool_ or not is_real:
        raise ValueError(f"{name} must contain real numeric values")
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2D array")
    arr64 = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr64)):
        raise ValueError(f"{name} contains non-finite values")
    max_abs = np.max(np.abs(arr64), axis=1, keepdims=True)
    if np.any(max_abs == 0.0):
        raise ValueError(f"{name} contains a zero vector")
    scaled = arr64 / max_abs
    normed = scaled / np.linalg.norm(scaled, axis=1, keepdims=True)
    out = np.ascontiguousarray(normed, dtype=np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} normalization produced non-finite values")
    return out


def search(queries: object, corpus: object, ids: Sequence[str], k: int = 3) -> list[list[str]]:
    """Return top-k cosine-similar corpus IDs per query via FAISS IndexFlatIP."""
    k = _validate_k(k)
    q_norm = _normalize_2d(queries, "queries")
    c_norm = _normalize_2d(corpus, "corpus")
    if q_norm.shape[1] != c_norm.shape[1]:
        raise ValueError(f"queries dim ({q_norm.shape[1]}) != corpus dim ({c_norm.shape[1]})")
    id_list = _validate_unique_ids(ids, "ids")
    n_corpus, dim = c_norm.shape
    if len(id_list) != n_corpus:
        raise ValueError(f"ids length ({len(id_list)}) != corpus rows ({n_corpus})")

    top_k = min(k, n_corpus)
    index = faiss.IndexFlatIP(dim)
    index.add(c_norm)
    scores, indices = index.search(q_norm, min(top_k + 1, n_corpus))

    results: list[list[str]] = []
    for qi in range(q_norm.shape[0]):
        row_scores, row_indices = scores[qi], indices[qi]
        if top_k < n_corpus and row_scores[top_k - 1] <= row_scores[top_k]:
            full_scores, full_indices = index.search(q_norm[qi : qi + 1], n_corpus)
            row_scores, row_indices = full_scores[0], full_indices[0]
        else:
            row_scores, row_indices = row_scores[:top_k], row_indices[:top_k]
        ranked = sorted(
            zip(row_scores.tolist(), row_indices.tolist()),
            key=lambda item: (-item[0], id_list[item[1]]),
        )
        results.append([id_list[idx] for _, idx in ranked[:top_k]])
    return results


def evaluate(
    rankings: Sequence[Sequence[str]],
    relevant: Sequence[AbstractSet[str]],
) -> dict[str, float]:
    """Compute mean hit@1, hit@3, MRR@3, and recall@3 over ranked ID lists."""
    ranking_rows = _as_sequence(rankings, "rankings")
    relevant_rows = _as_sequence(relevant, "relevant")
    if not ranking_rows or len(ranking_rows) != len(relevant_rows):
        raise ValueError("rankings and relevant must be non-empty and equal length")

    hit1 = hit3 = mrr3 = recall3 = 0.0
    for i, (raw_rank, raw_rel) in enumerate(zip(ranking_rows, relevant_rows)):
        ranked = _validate_unique_ids(raw_rank, f"rankings[{i}]", allow_empty=True)
        if not isinstance(raw_rel, AbstractSet) or not raw_rel:
            raise ValueError(f"relevant[{i}] must be a non-empty set of strings")
        rel: set[str] = set()
        for doc_id in raw_rel:
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError(f"relevant[{i}] must contain non-empty strings")
            rel.add(str(doc_id))

        top3 = ranked[:3]
        if top3 and top3[0] in rel:
            hit1 += 1.0
        hits = [rank for rank, doc_id in enumerate(top3, start=1) if doc_id in rel]
        if hits:
            hit3 += 1.0
            mrr3 += 1.0 / hits[0]
            recall3 += len(hits) / len(rel)

    n = float(len(ranking_rows))
    return {"hit@1": hit1 / n, "hit@3": hit3 / n, "MRR@3": mrr3 / n, "recall@3": recall3 / n}


def fuse(
    left: Sequence[Sequence[str]],
    right: Sequence[Sequence[str]],
    k: int = 3,
) -> list[list[str]]:
    """Fuse two aligned lists of rankings with Reciprocal Rank Fusion (RRF)."""
    k = _validate_k(k)
    left_rows = _as_sequence(left, "left")
    right_rows = _as_sequence(right, "right")
    if not left_rows or len(left_rows) != len(right_rows):
        raise ValueError("left and right must be non-empty and equal length")

    fused: list[list[str]] = []
    for i, (raw_left, raw_right) in enumerate(zip(left_rows, right_rows)):
        l_ids = _validate_unique_ids(raw_left, f"left[{i}]", allow_empty=True)
        r_ids = _validate_unique_ids(raw_right, f"right[{i}]", allow_empty=True)
        scores: dict[str, float] = {}
        for ranking in (l_ids, r_ids):
            for rank, doc_id in enumerate(ranking, start=1):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
        ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        fused.append([doc_id for doc_id, _ in ordered[:k]])
    return fused
