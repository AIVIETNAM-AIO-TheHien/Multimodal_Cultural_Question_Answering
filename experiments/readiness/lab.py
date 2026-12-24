"""Offline CPU lab CLI for MMQA readiness experiments.

Implements three deterministic, self-contained offline utilities with zero
network, GPU, API, or competition-data dependencies:
1. ``rag``: Lexical BM25 + sparse sklearn char (3-5) TF-IDF cosine retrieval
   fused with Reciprocal Rank Fusion (k=60), diacritic/apostrophe normalization,
   zero-match suppression, and optional post-hoc Recall@3 reporting.
2. ``sft``: Safe verification and quarantined entity-grouped JSONL packaging of
   Saudi candidate rows + tar archive images (no ``extractall``, no traversal,
   SHA-256 + bounded PIL decode, HF multimodal messages, no implicit splits).
3. ``paired``: Seeded image-group (cluster) paired bootstrap difference and 95%
   CI over precomputed per-example official F1 scores (does not compute the
   official scorer).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tarfile
from typing import Any
import unicodedata

OFFLINE_ENV_DEFAULTS: dict[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "CUDA_VISIBLE_DEVICES": "",
}


def enforce_offline_cpu_env() -> dict[str, str]:
    """Force offline and CPU-only environment variables."""
    for key, value in OFFLINE_ENV_DEFAULTS.items():
        os.environ[key] = value
    return {key: os.environ[key] for key in OFFLINE_ENV_DEFAULTS}


enforce_offline_cpu_env()

SCHEMA_VERSION = "mmqa.readiness.lab.v1"

RAG_DOC_KEYS: frozenset[str] = frozenset({"id", "title", "text", "url"})
RAG_QUERY_REQUIRED_KEYS: frozenset[str] = frozenset({"id", "question"})
RAG_QUERY_ALLOWED_KEYS: frozenset[str] = frozenset({"id", "question", "relevant_ids"})

SFT_REQUIRED_KEYS: frozenset[str] = frozenset(
    {"entity", "image", "sha256", "question", "answer", "kind"}
)
SFT_FORBIDDEN_KEYS: frozenset[str] = frozenset(
    {"split", "partition", "fold", "train_split", "eval_split", "devtest"}
)

PAIRED_REQUIRED_KEYS: frozenset[str] = frozenset({"id", "group", "f1"})

MAX_IMAGE_BYTES = 50 * 1024 * 1024  # 50 MiB hard cap per tar member
MAX_IMAGE_PIXELS = 25_000_000  # 25 MP hard cap before pixel decode

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")

# Apostrophes, Arabic transliteration ayn/hamza, and prime-like modifier marks.
_APOSTROPHE_CHARS = (
    "'\u2018\u2019\u201b`\u00b4\u02bc\u02bb\u02bd\u02be\u02bf\u02c8\u02ca\u02cb\u2032\u055a"
)
_APOSTROPHE_TRANS = str.maketrans("", "", _APOSTROPHE_CHARS)
_EXTRA_LATIN_FOLD = str.maketrans(
    {
        "đ": "d",
        "Đ": "d",
        "ħ": "h",
        "Ħ": "h",
        "ł": "l",
        "Ł": "l",
        "ø": "o",
        "Ø": "o",
        "ß": "ss",
    }
)
_NON_ALNUM_RE = re.compile(r"[^0-9a-z]+")


# ---------------------------------------------------------------------------
# Shared IO & safety helpers
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path, label: str) -> list[tuple[int, dict[str, Any]]]:
    """Read a non-empty JSONL file and verify every line is a JSON object."""
    if not path.is_file():
        raise FileNotFoundError(f"{label} file not found: {path}")
    records: list[tuple[int, dict[str, Any]]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{label} line {line_no}: invalid JSON ({exc})") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{label} line {line_no}: expected JSON object")
            records.append((line_no, obj))
    if not records:
        raise ValueError(f"{label} file contains no records: {path}")
    return records


def _require_nonempty_str(
    obj: dict[str, Any], key: str, context: str, *, allow_empty: bool = False
) -> str:
    if key not in obj:
        raise ValueError(f"{context}: missing required field '{key}'")
    value = obj[key]
    if not isinstance(value, str):
        raise ValueError(f"{context}: field '{key}' must be a string")
    if not allow_empty and not value.strip():
        raise ValueError(f"{context}: field '{key}' must be non-empty")
    return value


def _check_out_path_safe(out_path: Path, input_paths: list[Path]) -> None:
    """Refuse to overwrite existing outputs or collide with any input path."""
    resolved_out = out_path.resolve()
    for inp in input_paths:
        if resolved_out == inp.resolve():
            raise ValueError(f"Output path must not equal input path: {out_path}")
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output file: {out_path}")


def _write_text_exclusive(out_path: Path, content: str, input_paths: list[Path]) -> Path:
    """Create parent dirs and atomically create a new output file (never overwrites)."""
    _check_out_path_safe(out_path, input_paths)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(content)
    return out_path


# ---------------------------------------------------------------------------
# Subcommand 1: RAG (BM25 + sparse sklearn TF-IDF char 3-5 + RRF k=60)
# ---------------------------------------------------------------------------


def normalize_text(text: str) -> str:
    """Fold diacritics, remove apostrophes/hamza/ayn, lowercase, collapse spaces."""
    folded = unicodedata.normalize("NFKD", text)
    no_diacritics = "".join(ch for ch in folded if unicodedata.category(ch) != "Mn")
    no_diacritics = no_diacritics.translate(_EXTRA_LATIN_FOLD)
    no_apostrophes = no_diacritics.translate(_APOSTROPHE_TRANS).lower()
    cleaned = _NON_ALNUM_RE.sub(" ", no_apostrophes)
    return " ".join(cleaned.split())


def _make_excerpt(text: str, title: str, query_tokens: set[str], max_chars: int = 240) -> str:
    """Build a deterministic bounded excerpt centered near the first query token."""
    compact = " ".join(text.split())
    if not compact:
        compact = " ".join(title.split())
    if len(compact) <= max_chars:
        return compact

    start = 0
    if query_tokens:
        words = compact.split(" ")
        offset = 0
        for word in words:
            norm_word = normalize_text(word)
            if norm_word and any(tok in query_tokens for tok in norm_word.split()):
                start = max(0, offset - max_chars // 4)
                break
            offset += len(word) + 1

    if start > 0:
        space_pos = compact.find(" ", start)
        if space_pos != -1 and space_pos < len(compact) - 20:
            start = space_pos + 1

    end = start + max_chars
    if end < len(compact):
        cut = compact.rfind(" ", start, end)
        if cut > start + max_chars // 2:
            end = cut
    snippet = compact[start:end].strip()
    if start > 0:
        snippet = "..." + snippet
    if end < len(compact):
        snippet = snippet + "..."
    return snippet


class _BM25Index:
    """Deterministic inverted-index BM25 with strictly positive Lucene IDF."""

    def __init__(self, tokenized_docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.n_docs = len(tokenized_docs)
        self.k1 = k1
        self.b = b
        self.doc_lens = [len(tokens) for tokens in tokenized_docs]
        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 0.0
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for doc_idx, tokens in enumerate(tokenized_docs):
            counts = Counter(tokens)
            for term, tf in counts.items():
                postings[term].append((doc_idx, tf))
        self.postings: dict[str, list[tuple[int, int]]] = dict(postings)
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - len(plist) + 0.5) / (len(plist) + 0.5))
            for term, plist in self.postings.items()
        }

    def score_positive(self, query_tokens: list[str]) -> dict[int, float]:
        """Return strictly positive BM25 scores only for matching document indices."""
        if not query_tokens or self.avgdl <= 0.0:
            return {}
        scores: dict[int, float] = {}
        k1 = self.k1
        b = self.b
        avgdl = self.avgdl
        for term in query_tokens:
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf[term]
            for doc_idx, tf in plist:
                dl = self.doc_lens[doc_idx]
                denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
                scores[doc_idx] = scores.get(doc_idx, 0.0) + idf * (tf * (k1 + 1.0) / denom)
        return {idx: sc for idx, sc in scores.items() if sc > 0.0}


def _load_rag_docs(docs_path: Path) -> list[dict[str, str]]:
    """Load and strictly validate docs JSONL (id, title, text, url only; no QA corpus)."""
    raw_rows = _read_jsonl(docs_path, "docs")
    docs: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for line_no, obj in raw_rows:
        ctx = f"docs line {line_no}"
        keys = set(obj.keys())
        extra = sorted(keys - RAG_DOC_KEYS)
        missing = sorted(RAG_DOC_KEYS - keys)
        if extra:
            raise ValueError(
                f"{ctx}: disallowed extra field(s) {extra}; docs allow only "
                f"{sorted(RAG_DOC_KEYS)} (no QA corpus)"
            )
        if missing:
            raise ValueError(f"{ctx}: missing required field(s) {missing}")

        doc_id = _require_nonempty_str(obj, "id", ctx)
        if doc_id in seen_ids:
            raise ValueError(f"{ctx}: duplicate document id '{doc_id}'")
        seen_ids.add(doc_id)

        title = _require_nonempty_str(obj, "title", ctx, allow_empty=True)
        text = _require_nonempty_str(obj, "text", ctx, allow_empty=True)
        url = _require_nonempty_str(obj, "url", ctx, allow_empty=True)

        norm_combined = normalize_text(f"{title} {text}")
        if not norm_combined:
            raise ValueError(f"{ctx}: doc '{doc_id}' has no indexable text in title/text")

        docs.append(
            {
                "id": doc_id,
                "title": title,
                "text": text,
                "url": url,
                "_norm": norm_combined,
            }
        )
    return docs


def _load_rag_queries(queries_path: Path) -> tuple[list[dict[str, str]], dict[str, list[str]]]:
    """Load queries and isolate optional relevant_ids from ranking inputs."""
    raw_rows = _read_jsonl(queries_path, "queries")
    ranking_queries: list[dict[str, str]] = []
    labels_by_id: dict[str, list[str]] = {}
    seen_ids: set[str] = set()

    for line_no, obj in raw_rows:
        ctx = f"queries line {line_no}"
        keys = set(obj.keys())
        extra = sorted(keys - RAG_QUERY_ALLOWED_KEYS)
        missing = sorted(RAG_QUERY_REQUIRED_KEYS - keys)
        if extra:
            raise ValueError(
                f"{ctx}: disallowed extra field(s) {extra}; queries allow only "
                f"{sorted(RAG_QUERY_ALLOWED_KEYS)}"
            )
        if missing:
            raise ValueError(f"{ctx}: missing required field(s) {missing}")

        qid = _require_nonempty_str(obj, "id", ctx)
        if qid in seen_ids:
            raise ValueError(f"{ctx}: duplicate query id '{qid}'")
        seen_ids.add(qid)

        question = _require_nonempty_str(obj, "question", ctx)
        ranking_queries.append({"id": qid, "question": question})

        if "relevant_ids" in obj and obj["relevant_ids"] is not None:
            rel = obj["relevant_ids"]
            if not isinstance(rel, list):
                raise ValueError(f"{ctx}: 'relevant_ids' must be a list of strings")
            cleaned_rel: list[str] = []
            seen_rel: set[str] = set()
            for item in rel:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError(f"{ctx}: every entry in 'relevant_ids' must be a non-empty string")
                if item not in seen_rel:
                    seen_rel.add(item)
                    cleaned_rel.append(item)
            if cleaned_rel:
                labels_by_id[qid] = cleaned_rel

    return ranking_queries, labels_by_id


def _rank_queries_unlabelled(
    docs: list[dict[str, str]],
    ranking_queries: list[dict[str, str]],
    *,
    top_k: int = 3,
    rrf_k: int = 60,
    excerpt_chars: int = 240,
) -> list[dict[str, Any]]:
    """Rank docs for queries strictly without access to any relevance labels."""
    from scipy import sparse
    from sklearn.feature_extraction.text import TfidfVectorizer

    doc_ids = [d["id"] for d in docs]
    norm_docs = [d["_norm"] for d in docs]
    tokenized_docs = [text.split() for text in norm_docs]

    bm25_index = _BM25Index(tokenized_docs)

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        norm="l2",
        sublinear_tf=True,
        lowercase=False,
    )
    doc_tfidf = vectorizer.fit_transform(norm_docs)
    if not sparse.issparse(doc_tfidf):
        raise RuntimeError("Expected sparse TF-IDF document matrix")

    norm_queries = [normalize_text(q["question"]) for q in ranking_queries]
    query_tfidf = vectorizer.transform(norm_queries)

    results: list[dict[str, Any]] = []
    for q_idx, query in enumerate(ranking_queries):
        norm_q = norm_queries[q_idx]
        q_tokens = norm_q.split() if norm_q else []
        q_token_set = set(q_tokens)

        # 1. BM25 positive-only ranking (avoid zero matches)
        bm25_pos = bm25_index.score_positive(q_tokens)
        bm25_order = sorted(bm25_pos.keys(), key=lambda i: (-bm25_pos[i], doc_ids[i]))
        bm25_rank_map = {doc_idx: rank for rank, doc_idx in enumerate(bm25_order, start=1)}

        # 2. Sparse sklearn char 3-5 TF-IDF cosine positive-only ranking
        q_vec = query_tfidf.getrow(q_idx)
        tfidf_pos: dict[int, float] = {}
        if q_vec.nnz > 0:
            dot_col = doc_tfidf.dot(q_vec.T).tocoo()
            for row_i, val in zip(dot_col.row.tolist(), dot_col.data.tolist()):
                fval = float(val)
                if fval > 0.0:
                    tfidf_pos[int(row_i)] = fval
        tfidf_order = sorted(tfidf_pos.keys(), key=lambda i: (-tfidf_pos[i], doc_ids[i]))
        tfidf_rank_map = {doc_idx: rank for rank, doc_idx in enumerate(tfidf_order, start=1)}

        # 3. Reciprocal Rank Fusion (k=60) over positive matches only
        candidate_indices = set(bm25_rank_map.keys()) | set(tfidf_rank_map.keys())
        rrf_scores: dict[int, float] = {}
        for doc_idx in candidate_indices:
            score = 0.0
            if doc_idx in bm25_rank_map:
                score += 1.0 / (rrf_k + bm25_rank_map[doc_idx])
            if doc_idx in tfidf_rank_map:
                score += 1.0 / (rrf_k + tfidf_rank_map[doc_idx])
            rrf_scores[doc_idx] = score

        rrf_order = sorted(rrf_scores.keys(), key=lambda i: (-rrf_scores[i], doc_ids[i]))

        top_evidence: list[dict[str, Any]] = []
        for rank, doc_idx in enumerate(rrf_order[:top_k], start=1):
            doc = docs[doc_idx]
            top_evidence.append(
                {
                    "rank": rank,
                    "id": doc["id"],
                    "title": doc["title"],
                    "excerpt": _make_excerpt(
                        doc["text"], doc["title"], q_token_set, max_chars=excerpt_chars
                    ),
                    "url": doc["url"],
                    "rrf_score": round(rrf_scores[doc_idx], 8),
                    "bm25_score": round(bm25_pos.get(doc_idx, 0.0), 8),
                    "bm25_rank": bm25_rank_map.get(doc_idx),
                    "tfidf_score": round(tfidf_pos.get(doc_idx, 0.0), 8),
                    "tfidf_rank": tfidf_rank_map.get(doc_idx),
                }
            )

        results.append(
            {
                "id": query["id"],
                "question": query["question"],
                "normalized_question": norm_q,
                "top_k": top_evidence,
                "method_top_k_ids": {
                    "bm25": [doc_ids[i] for i in bm25_order[:top_k]],
                    "tfidf_char_3_5": [doc_ids[i] for i in tfidf_order[:top_k]],
                    "rrf": [doc_ids[i] for i in rrf_order[:top_k]],
                },
            }
        )

    return results


def _evaluate_recall_at_k(
    results: list[dict[str, Any]],
    labels_by_id: dict[str, list[str]],
    *,
    top_k: int = 3,
) -> dict[str, Any] | None:
    """Compute post-hoc Recall@k by method without touching ranking results."""
    if not labels_by_id:
        for row in results:
            row["evaluation"] = None
        return None

    methods = ("bm25", "tfidf_char_3_5", "rrf")
    recall_sums = {m: 0.0 for m in methods}
    hit_sums = {m: 0.0 for m in methods}
    labelled_count = 0

    for row in results:
        qid = row["id"]
        rel_ids = labels_by_id.get(qid)
        if not rel_ids:
            row["evaluation"] = None
            continue
        labelled_count += 1
        rel_set = set(rel_ids)
        per_method_recall: dict[str, float] = {}
        per_method_hit: dict[str, bool] = {}
        for method in methods:
            retrieved = row["method_top_k_ids"][method][:top_k]
            hits = len(rel_set.intersection(retrieved))
            rec = hits / len(rel_set)
            hit = hits > 0
            recall_sums[method] += rec
            hit_sums[method] += 1.0 if hit else 0.0
            per_method_recall[method] = round(rec, 6)
            per_method_hit[method] = hit
        row["evaluation"] = {
            "relevant_ids": rel_ids,
            f"recall_at_{top_k}": per_method_recall,
            f"hit_at_{top_k}": per_method_hit,
        }

    return {
        "labelled_queries": labelled_count,
        f"recall_at_{top_k}": {
            m: round(recall_sums[m] / labelled_count, 6) for m in methods
        },
        f"hit_at_{top_k}": {
            m: round(hit_sums[m] / labelled_count, 6) for m in methods
        },
    }


def run_rag(
    docs_path: Path,
    queries_path: Path,
    out_path: Path,
    *,
    top_k: int = 3,
    rrf_k: int = 60,
    excerpt_chars: int = 240,
) -> dict[str, Any]:
    """Run offline lexical + char TF-IDF RRF retrieval and write JSON output."""
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if rrf_k < 1:
        raise ValueError("rrf_k must be >= 1")
    if excerpt_chars < 20:
        raise ValueError("excerpt_chars must be >= 20")

    _check_out_path_safe(out_path, [docs_path, queries_path])
    docs = _load_rag_docs(docs_path)
    ranking_queries, labels_by_id = _load_rag_queries(queries_path)

    ranked_results = _rank_queries_unlabelled(
        docs,
        ranking_queries,
        top_k=top_k,
        rrf_k=rrf_k,
        excerpt_chars=excerpt_chars,
    )
    metrics = _evaluate_recall_at_k(ranked_results, labels_by_id, top_k=top_k)

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "command": "rag",
        "retrieval": {
            "methods": ["bm25", "tfidf_char_3_5", "rrf"],
            "tfidf_analyzer": "char_wb",
            "tfidf_ngram_range": [3, 5],
            "rrf_k": rrf_k,
            "top_k": top_k,
            "zero_match_policy": "excluded",
            "labels_used_in_ranking": False,
        },
        "doc_count": len(docs),
        "query_count": len(ranking_queries),
        "labelled_query_count": len(labels_by_id),
        "metrics": metrics,
        "results": ranked_results,
    }
    serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    _write_text_exclusive(out_path, serialized, [docs_path, queries_path])
    return payload


# ---------------------------------------------------------------------------
# Subcommand 2: SFT (Quarantined Saudi candidate verification & HF messages)
# ---------------------------------------------------------------------------


def _validate_tar_member_name(name: str, context: str) -> str:
    """Validate and normalize a safe relative POSIX tar member path."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{context}: empty tar member path")
    if "\x00" in name:
        raise ValueError(f"{context}: NUL byte in tar member path")
    if "\\" in name:
        raise ValueError(f"{context}: backslash disallowed in tar member path '{name}'")
    if name.startswith("/") or _DRIVE_PREFIX_RE.match(name):
        raise ValueError(f"{context}: absolute tar member path disallowed '{name}'")

    raw_parts = name.split("/")
    cleaned_parts: list[str] = []
    for idx, part in enumerate(raw_parts):
        if part == "..":
            raise ValueError(f"{context}: path traversal '..' disallowed in '{name}'")
        if part == "" or (part == "." and idx == 0):
            continue
        if part == ".":
            continue
        cleaned_parts.append(part)

    if not cleaned_parts:
        raise ValueError(f"{context}: tar member path resolves to empty '{name}'")
    return "/".join(cleaned_parts)


def _safe_decode_image_bytes(raw_bytes: bytes, context: str) -> dict[str, Any]:
    """Decode and validate image bytes safely with Pillow under pixel bounds."""
    from PIL import Image, UnidentifiedImageError

    if not raw_bytes:
        raise ValueError(f"{context}: empty image bytes")
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            width, height = img.size
            if width <= 0 or height <= 0:
                raise ValueError(f"{context}: invalid image dimensions {width}x{height}")
            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError(
                    f"{context}: image pixel count {width * height} exceeds cap {MAX_IMAGE_PIXELS}"
                )
            img_format = img.format
            img_mode = img.mode
            if not img_format:
                raise ValueError(f"{context}: unrecognized image format")
            img.load()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError(f"{context}: unsafe or corrupt image bytes ({exc})") from exc

    return {
        "format": str(img_format),
        "width": int(width),
        "height": int(height),
        "mode": str(img_mode),
        "bytes": len(raw_bytes),
    }


def _read_verified_tar_member(
    tar: tarfile.TarFile,
    members_by_norm: dict[str, tarfile.TarInfo],
    requested_member: str,
    expected_sha256: str,
    context: str,
) -> tuple[str, bytes, dict[str, Any]]:
    """Safely read one regular tar member without extracting, verify hash and PIL decode."""
    norm_member = _validate_tar_member_name(requested_member, context)
    member = members_by_norm.get(norm_member)
    if member is None:
        raise ValueError(f"{context}: tar member not found '{norm_member}'")
    if member.issym() or member.islnk() or not member.isfile():
        raise ValueError(f"{context}: tar member '{norm_member}' is not a regular file")
    if member.size < 0 or member.size > MAX_IMAGE_BYTES:
        raise ValueError(
            f"{context}: tar member '{norm_member}' size {member.size} exceeds cap {MAX_IMAGE_BYTES}"
        )

    extracted = tar.extractfile(member)
    if extracted is None:
        raise ValueError(f"{context}: unable to read tar member '{norm_member}'")
    with extracted:
        raw_bytes = extracted.read(MAX_IMAGE_BYTES + 1)
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise ValueError(
            f"{context}: tar member '{norm_member}' stream exceeded cap {MAX_IMAGE_BYTES}"
        )

    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"{context}: sha256 mismatch for '{norm_member}': "
            f"expected {expected_sha256}, got {actual_sha256}"
        )

    img_meta = _safe_decode_image_bytes(raw_bytes, f"{context} ({norm_member})")
    return norm_member, raw_bytes, img_meta


def _index_tar_members(tar: tarfile.TarFile, archive_path: Path) -> dict[str, tarfile.TarInfo]:
    """Index archive regular-file members while rejecting unsafe member paths."""
    members_by_norm: dict[str, tarfile.TarInfo] = {}
    for member in tar.getmembers():
        if member.isdir():
            continue
        norm_name = _validate_tar_member_name(
            member.name, f"archive '{archive_path.name}' member '{member.name}'"
        )
        if norm_name in members_by_norm:
            raise ValueError(
                f"archive '{archive_path.name}': duplicate member path '{norm_name}'"
            )
        members_by_norm[norm_name] = member
    return members_by_norm


def resolve_image_ref(image_ref: dict[str, Any]) -> bytes:
    """Resolve a quarantined SFT record's image_ref directly to verified raw image bytes."""
    if not isinstance(image_ref, dict):
        raise ValueError("image_ref must be a dict")
    archive_str = _require_nonempty_str(image_ref, "archive", "image_ref")
    member_str = _require_nonempty_str(image_ref, "member", "image_ref")
    sha256_str = _require_nonempty_str(image_ref, "sha256", "image_ref")
    if not _SHA256_RE.match(sha256_str):
        raise ValueError("image_ref: invalid sha256 digest format")
    archive_path = Path(archive_str)
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    with tarfile.open(archive_path, mode="r:*") as tar:
        members_by_norm = _index_tar_members(tar, archive_path)
        _, raw_bytes, _ = _read_verified_tar_member(
            tar, members_by_norm, member_str, sha256_str.lower(), "image_ref"
        )
    return raw_bytes


def _load_sft_rows(rows_path: Path) -> list[dict[str, str]]:
    """Load and validate Saudi candidate JSONL rows."""
    raw_rows = _read_jsonl(rows_path, "sft rows")
    validated: list[dict[str, str]] = []
    for line_no, obj in raw_rows:
        ctx = f"sft rows line {line_no}"
        forbidden = sorted(set(obj.keys()) & SFT_FORBIDDEN_KEYS)
        if forbidden:
            raise ValueError(
                f"{ctx}: disallowed split/leakage field(s) {forbidden}; no implicit splits allowed"
            )
        missing = sorted(SFT_REQUIRED_KEYS - set(obj.keys()))
        if missing:
            raise ValueError(f"{ctx}: missing required field(s) {missing}")

        entity = _require_nonempty_str(obj, "entity", ctx).strip()
        image = _require_nonempty_str(obj, "image", ctx).strip()
        _validate_tar_member_name(image, ctx)
        sha256 = _require_nonempty_str(obj, "sha256", ctx).strip()
        if not _SHA256_RE.match(sha256):
            raise ValueError(f"{ctx}: invalid sha256 hex digest '{sha256}'")
        question = _require_nonempty_str(obj, "question", ctx).strip()
        answer = _require_nonempty_str(obj, "answer", ctx).strip()
        kind = _require_nonempty_str(obj, "kind", ctx).strip()

        validated.append(
            {
                "entity": entity,
                "image": image,
                "sha256": sha256.lower(),
                "question": question,
                "answer": answer,
                "kind": kind,
            }
        )
    return validated


def run_sft(rows_path: Path, archive_path: Path, out_path: Path) -> dict[str, Any]:
    """Verify tar-backed Saudi candidate rows and write quarantined entity-grouped JSONL."""
    _check_out_path_safe(out_path, [rows_path, archive_path])
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    rows = _load_sft_rows(rows_path)
    resolved_archive = archive_path.resolve().as_posix()

    verified_cache: dict[tuple[str, str], tuple[str, dict[str, Any]]] = {}
    grouped_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)

    try:
        tar_ctx = tarfile.open(archive_path, mode="r:*")
    except tarfile.TarError as exc:
        raise ValueError(f"Invalid or unreadable tar archive '{archive_path}': {exc}") from exc

    with tar_ctx as tar:
        members_by_norm = _index_tar_members(tar, archive_path)
        for idx, row in enumerate(rows, start=1):
            ctx = f"sft row {idx}"
            cache_key = (row["image"], row["sha256"])
            if cache_key in verified_cache:
                norm_member, img_meta = verified_cache[cache_key]
            else:
                norm_member, _, img_meta = _read_verified_tar_member(
                    tar, members_by_norm, row["image"], row["sha256"], ctx
                )
                verified_cache[cache_key] = (norm_member, img_meta)

            grouped_rows[row["entity"]].append(
                {
                    "entity": row["entity"],
                    "kind": row["kind"],
                    "question": row["question"],
                    "answer": row["answer"],
                    "image_ref": {
                        "archive": resolved_archive,
                        "member": norm_member,
                        "sha256": row["sha256"],
                        "bytes": img_meta["bytes"],
                        "format": img_meta["format"],
                        "width": img_meta["width"],
                        "height": img_meta["height"],
                        "mode": img_meta["mode"],
                    },
                }
            )

    output_lines: list[str] = []
    record_num = 0
    entity_counts: dict[str, int] = {}
    unique_hashes: set[str] = set()

    for entity in sorted(grouped_rows.keys()):
        items = sorted(
            grouped_rows[entity],
            key=lambda item: (
                item["image_ref"]["member"],
                item["image_ref"]["sha256"],
                item["kind"],
                item["question"],
                item["answer"],
            ),
        )
        group_size = len(items)
        entity_counts[entity] = group_size
        for member_idx, item in enumerate(items):
            record_num += 1
            unique_hashes.add(item["image_ref"]["sha256"])
            record = {
                "record_id": f"sft-{record_num:06d}",
                "schema_version": SCHEMA_VERSION,
                "quarantined": True,
                "quarantine_status": "quarantined_external_unsplit",
                "entity": entity,
                "entity_group_size": group_size,
                "entity_member_index": member_idx,
                "kind": item["kind"],
                "image_ref": item["image_ref"],
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": item["question"]},
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": item["answer"]},
                        ],
                    },
                ],
            }
            output_lines.append(json.dumps(record, sort_keys=True, ensure_ascii=False))

    _write_text_exclusive(out_path, "\n".join(output_lines) + "\n", [rows_path, archive_path])

    return {
        "schema_version": SCHEMA_VERSION,
        "command": "sft",
        "quarantined": True,
        "splits_created": False,
        "training_performed": False,
        "row_count": record_num,
        "entity_count": len(entity_counts),
        "unique_image_sha256_count": len(unique_hashes),
        "out_path": str(out_path),
    }


# ---------------------------------------------------------------------------
# Subcommand 3: PAIRED (Cluster/image-group paired bootstrap CI on precomputed F1)
# ---------------------------------------------------------------------------


def _load_paired_scores(path: Path, label: str) -> dict[str, tuple[str, float]]:
    """Load precomputed per-example official F1 rows with strict unique id, group, finite f1."""
    raw_rows = _read_jsonl(path, label)
    parsed: dict[str, tuple[str, float]] = {}
    for line_no, obj in raw_rows:
        ctx = f"{label} line {line_no}"
        missing = sorted(PAIRED_REQUIRED_KEYS - set(obj.keys()))
        if missing:
            raise ValueError(f"{ctx}: missing required field(s) {missing}")

        ex_id = _require_nonempty_str(obj, "id", ctx)
        if ex_id in parsed:
            raise ValueError(f"{ctx}: duplicate id '{ex_id}'")

        group = _require_nonempty_str(obj, "group", ctx)
        raw_f1 = obj["f1"]
        if isinstance(raw_f1, bool) or not isinstance(raw_f1, (int, float)):
            raise ValueError(f"{ctx}: field 'f1' must be a finite number")
        f1_val = float(raw_f1)
        if not math.isfinite(f1_val):
            raise ValueError(f"{ctx}: field 'f1' must be finite (got {raw_f1!r})")

        parsed[ex_id] = (group, f1_val)
    return parsed


def run_paired(
    baseline_path: Path,
    candidate_path: Path,
    *,
    out_path: Path | None = None,
    seed: int = 42,
    n_resamples: int = 2000,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run seeded image-group paired bootstrap over precomputed per-example F1 scores."""
    import numpy as np

    if n_resamples < 2:
        raise ValueError(
            f"n_resamples must be >= 2 to compute a paired bootstrap CI (got {n_resamples})"
        )
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1")
    if out_path is not None:
        _check_out_path_safe(out_path, [baseline_path, candidate_path])

    baseline = _load_paired_scores(baseline_path, "baseline")
    candidate = _load_paired_scores(candidate_path, "candidate")

    base_ids = set(baseline.keys())
    cand_ids = set(candidate.keys())
    if base_ids != cand_ids:
        only_base = sorted(base_ids - cand_ids)[:5]
        only_cand = sorted(cand_ids - base_ids)[:5]
        raise ValueError(
            f"Baseline and candidate IDs must match exactly "
            f"(only_in_baseline={only_base}, only_in_candidate={only_cand})"
        )

    group_stats: dict[str, list[float]] = {}
    # Each entry: [count, base_sum, cand_sum]
    for ex_id in sorted(base_ids):
        b_group, b_f1 = baseline[ex_id]
        c_group, c_f1 = candidate[ex_id]
        if b_group != c_group:
            raise ValueError(
                f"Group mismatch for id '{ex_id}': baseline='{b_group}' vs candidate='{c_group}'"
            )
        entry = group_stats.get(b_group)
        if entry is None:
            group_stats[b_group] = [1.0, b_f1, c_f1]
        else:
            entry[0] += 1.0
            entry[1] += b_f1
            entry[2] += c_f1

    sorted_groups = sorted(group_stats.keys())
    n_groups = len(sorted_groups)
    if n_groups < 2:
        raise ValueError(
            f"At least 2 distinct image groups are required for paired bootstrap CI (got {n_groups})"
        )
    group_counts = np.array([group_stats[g][0] for g in sorted_groups], dtype=np.float64)
    group_base_sums = np.array([group_stats[g][1] for g in sorted_groups], dtype=np.float64)
    group_cand_sums = np.array([group_stats[g][2] for g in sorted_groups], dtype=np.float64)
    group_diff_sums = group_cand_sums - group_base_sums

    total_examples = int(group_counts.sum())
    baseline_mean = float(group_base_sums.sum() / total_examples)
    candidate_mean = float(group_cand_sums.sum() / total_examples)
    observed_diff = float(group_diff_sums.sum() / total_examples)

    # Stream one cluster-resample draw at a time: O(G + R) memory, no giant arrays.
    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(n_resamples, dtype=np.float64)
    for r_idx in range(n_resamples):
        sampled_groups = rng.integers(0, n_groups, size=n_groups)
        boot_diffs[r_idx] = (
            group_diff_sums[sampled_groups].sum() / group_counts[sampled_groups].sum()
        )

    ci_low, ci_high = (
        float(val) for val in np.quantile(boot_diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
    )
    boot_mean = float(boot_diffs.mean())
    boot_std = float(boot_diffs.std(ddof=1))

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "command": "paired",
        "computes_official_metric": False,
        "resampling_unit": "image_group",
        "seed": seed,
        "n_resamples": n_resamples,
        "confidence_level": round(1.0 - alpha, 6),
        "n_examples": total_examples,
        "n_groups": n_groups,
        "baseline_mean_f1": round(baseline_mean, 8),
        "candidate_mean_f1": round(candidate_mean, 8),
        "observed_diff_f1": round(observed_diff, 8),
        "bootstrap_mean_diff_f1": round(boot_mean, 8),
        "bootstrap_std_diff_f1": round(boot_std, 8),
        "ci_low": round(ci_low, 8),
        "ci_high": round(ci_high, 8),
        "ci_95": [round(ci_low, 8), round(ci_high, 8)] if math.isclose(alpha, 0.05) else None,
        "ci_strictly_above_zero": bool(ci_low > 0.0),
        "ci_strictly_below_zero": bool(ci_high < 0.0),
    }

    if out_path is not None:
        serialized = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        _write_text_exclusive(out_path, serialized, [baseline_path, candidate_path])

    return report


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline CPU lab CLI for lexical RAG, quarantined SFT packaging, and paired image-group bootstrap."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_rag = sub.add_parser(
        "rag",
        help="BM25 + sparse sklearn char(3-5) TF-IDF cosine retrieval fused with RRF (k=60).",
    )
    p_rag.add_argument("--docs", required=True, type=Path, help="Docs JSONL (id,title,text,url only).")
    p_rag.add_argument(
        "--queries",
        required=True,
        type=Path,
        help="Queries JSONL (id,question, optional relevant_ids).",
    )
    p_rag.add_argument("--out", required=True, type=Path, help="New JSON output path (no overwrite).")
    p_rag.add_argument("--top-k", type=int, default=3, help="Top-k results per query (default: 3).")
    p_rag.add_argument("--rrf-k", type=int, default=60, help="RRF constant k (default: 60).")
    p_rag.add_argument(
        "--excerpt-chars", type=int, default=240, help="Max excerpt length in characters."
    )

    p_sft = sub.add_parser(
        "sft",
        help="Verify tar-backed Saudi candidate rows and emit quarantined entity-grouped JSONL.",
    )
    p_sft.add_argument("--rows", required=True, type=Path, help="Candidate rows JSONL.")
    p_sft.add_argument("--archive", required=True, type=Path, help="Tar/tar.gz image archive.")
    p_sft.add_argument("--out", required=True, type=Path, help="New JSONL output path (no overwrite).")

    p_paired = sub.add_parser(
        "paired",
        help="Seeded image-group paired bootstrap CI over precomputed per-example F1 JSONL files.",
    )
    p_paired.add_argument("--baseline", required=True, type=Path, help="Baseline per-example F1 JSONL.")
    p_paired.add_argument("--candidate", required=True, type=Path, help="Candidate per-example F1 JSONL.")
    p_paired.add_argument(
        "--out", required=False, default=None, type=Path, help="Optional new JSON output path."
    )
    p_paired.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed (default: 42).")
    p_paired.add_argument(
        "--n-resamples",
        type=int,
        default=2000,
        help="Number of bootstrap resamples (minimum 2; default: 2000).",
    )
    p_paired.add_argument(
        "--alpha", type=float, default=0.05, help="Two-sided alpha for CI (default: 0.05 -> 95% CI)."
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    enforce_offline_cpu_env()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "rag":
            report = run_rag(
                args.docs,
                args.queries,
                args.out,
                top_k=args.top_k,
                rrf_k=args.rrf_k,
                excerpt_chars=args.excerpt_chars,
            )
            summary = {
                "command": "rag",
                "doc_count": report["doc_count"],
                "query_count": report["query_count"],
                "labelled_query_count": report["labelled_query_count"],
                "metrics": report["metrics"],
                "out_path": str(args.out),
            }
            print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
        elif args.command == "sft":
            summary = run_sft(args.rows, args.archive, args.out)
            print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
        elif args.command == "paired":
            report = run_paired(
                args.baseline,
                args.candidate,
                out_path=args.out,
                seed=args.seed,
                n_resamples=args.n_resamples,
                alpha=args.alpha,
            )
            print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
        else:
            parser.error(f"Unknown command: {args.command}")
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
